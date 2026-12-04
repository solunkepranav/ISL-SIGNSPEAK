from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError

from backend.app.schemas import CaptureSampleRequest, PredictRequest, PredictResponse
from ml.data.dataset import ISLSample, load_dataset_npz, save_dataset_npz
from ml.experts.selector import ExpertError, ExpertSelector, LoadedExpert
from ml.experts.vocabulary import CATEGORY_CLASSES
from ml.features.landmarks import (
    FeatureValidationError,
    extract_two_hand_features,
    normalize_two_hand_sequence,
    summarize_sequence_for_router,
)
from ml.router.router import (
    Router,
    RouterInputError,
    RouterNotLoadedError,
    RouterPredictionError,
)


class SignSpeakService:
    """Holds loaded Router and 4 Experts for inference and live demo calibration."""

    def __init__(
        self,
        artifacts_root: str | Path = "artifacts",
        webcam_dataset_path: str | Path = "datasets/processed/webcam_calibration.npz",
    ) -> None:
        self.artifacts_root = Path(artifacts_root)
        self.webcam_dataset_path = Path(webcam_dataset_path)
        self.router = Router(timeout_seconds=1.0)
        self.selector: ExpertSelector | None = None

    def load(self) -> None:
        router_dir = self.artifacts_root / "router"
        self.router.load(router_dir / "model.joblib", router_dir / "config.json")
        dir_map = {
            "ALPHABET": "alphabet",
            "NUMBER": "numbers",
            "WORD": "words",
            "PHRASE": "phrases",
        }
        experts = {
            cat: LoadedExpert.from_artifacts(cat, self.artifacts_root / sub, prefer_cuda=True)
            for cat, sub in dir_map.items()
        }
        self.selector = ExpertSelector(experts)

    def _prepare_inputs(self, req: PredictRequest) -> tuple[np.ndarray, np.ndarray | None]:
        seq_arr: np.ndarray | None = None
        if req.raw_sequence_hands is not None:
            seq_frames = [
                extract_two_hand_features(hands=frame_hands, allow_empty=True)
                for frame_hands in req.raw_sequence_hands
            ]
            seq_arr = normalize_two_hand_sequence(seq_frames, target_length=24)
        elif req.sequence_features is not None:
            seq_arr = normalize_two_hand_sequence(
                np.asarray(req.sequence_features, dtype=np.float32), target_length=24
            )

        if req.raw_hands is not None:
            static_arr = extract_two_hand_features(
                hands=req.raw_hands, handedness=req.handedness
            )
        elif req.static_features is not None:
            static_arr = np.asarray(req.static_features, dtype=np.float32)
        elif seq_arr is not None:
            static_arr = summarize_sequence_for_router(seq_arr)
        else:
            raise RouterInputError("Missing landmark or feature inputs.")

        return static_arr, seq_arr

    def predict(self, req: PredictRequest) -> PredictResponse:
        if not self.router.is_loaded or self.selector is None:
            raise RouterNotLoadedError("SignSpeak models are not loaded.")
        try:
            static_arr, seq_arr = self._prepare_inputs(req)
        except FeatureValidationError as exc:
            raise RouterInputError(str(exc)) from exc

        routing = self.router.route(static_arr)
        if (
            req.min_confidence is not None
            and req.override_category is None
            and routing.accepted
            and routing.confidence < req.min_confidence
        ):
            return PredictResponse(
                accepted=False,
                category=None,
                label=None,
                router_confidence=routing.confidence,
                expert_confidence=None,
                reason="low_confidence",
            )

        result = self.selector.select_and_predict(
            routing,
            static_features=static_arr,
            sequence_features=seq_arr,
            override_category=req.override_category,
        )
        if (
            req.min_confidence is not None
            and result.accepted
            and result.expert_confidence is not None
            and result.expert_confidence < req.min_confidence
        ):
            return PredictResponse(
                accepted=False,
                category=result.category,
                label=None,
                router_confidence=result.router_confidence,
                expert_confidence=result.expert_confidence,
                reason="expert_low_confidence",
            )

        return PredictResponse(
            accepted=result.accepted,
            category=result.category,
            label=result.label,
            router_confidence=result.router_confidence,
            expert_confidence=result.expert_confidence,
            reason=result.reason,
        )

    def capture_sample(self, req: CaptureSampleRequest) -> dict[str, object]:
        if req.label not in CATEGORY_CLASSES[req.category]:
            raise RouterInputError(
                f"Label {req.label!r} is not in category {req.category!r}."
            )
        static_arr = np.asarray(req.static_features, dtype=np.float32)
        if req.sequence_features is not None:
            seq_arr = normalize_two_hand_sequence(
                np.asarray(req.sequence_features, dtype=np.float32), target_length=24
            )
        else:
            seq_arr = np.repeat(static_arr[None, :], 24, axis=0)

        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
        sample = ISLSample(
            sample_id=f"cam_{req.category}_{stamp}_{uuid4().hex[:8]}",
            signer_id=req.signer_id,
            category=req.category,
            label=req.label,
            static_features=static_arr,
            sequence_features=seq_arr,
        )
        existing = (
            load_dataset_npz(self.webcam_dataset_path)
            if self.webcam_dataset_path.exists()
            else []
        )
        existing.append(sample)
        save_dataset_npz(existing, self.webcam_dataset_path)
        return {
            "saved_total": len(existing),
            "category": req.category,
            "label": req.label,
        }

    def adapt_from_webcam(self) -> dict[str, object]:
        if not self.webcam_dataset_path.exists():
            raise RouterInputError("No webcam calibration samples recorded yet.")
        from ml.training.train_cuda import train_all_cuda

        summary = train_all_cuda(
            artifacts_dir=self.artifacts_root,
            extra_dataset_path=self.webcam_dataset_path,
            extra_repeat=12,
            epochs_static=35,
            epochs_seq=35,
            require_cuda=False,
        )
        self.load()
        return {
            "status": "adapted",
            "models": summary["models"],
            "experiments": summary["experiments"],
        }


def create_app(service: SignSpeakService | None = None) -> FastAPI:
    svc = service or SignSpeakService()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if not svc.router.is_loaded and (svc.artifacts_root / "router" / "model.joblib").exists():
            svc.load()
        yield
        svc.router.close()

    app = FastAPI(title="ISL SignSpeak API", version="0.2.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.service = svc

    @app.get("/health")
    async def health() -> dict[str, object]:
        return {
            "status": "ok",
            "models_loaded": svc.router.is_loaded and svc.selector is not None,
        }

    @app.get("/classes")
    async def get_classes() -> dict[str, list[str]]:
        return {cat: list(labels) for cat, labels in CATEGORY_CLASSES.items()}

    @app.post("/predict", response_model=PredictResponse)
    async def predict(req: PredictRequest) -> PredictResponse:
        try:
            return svc.predict(req)
        except RouterNotLoadedError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except RouterInputError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/demo/capture")
    async def demo_capture(req: CaptureSampleRequest) -> dict[str, object]:
        try:
            return svc.capture_sample(req)
        except (RouterInputError, FeatureValidationError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/demo/adapt")
    async def demo_adapt() -> dict[str, object]:
        try:
            return svc.adapt_from_webcam()
        except RouterInputError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.websocket("/ws/recognize")
    async def ws_recognize(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            while True:
                payload = await websocket.receive_json()
                req = PredictRequest(**payload)
                resp = svc.predict(req)
                await websocket.send_json(resp.model_dump())
        except WebSocketDisconnect:
            return
        except (
            ValidationError,
            ValueError,
            RouterInputError,
            RouterNotLoadedError,
            RouterPredictionError,
            ExpertError,
            RuntimeError,
        ) as exc:
            await websocket.send_json({"accepted": False, "reason": str(exc)})
            await websocket.close(code=1011)

    return app


app = create_app()
