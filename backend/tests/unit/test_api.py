from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pytest
import torch
from fastapi import HTTPException, WebSocketDisconnect
from pydantic import ValidationError

from backend.app.main import SignSpeakService, create_app
from backend.app.schemas import PredictRequest
from ml.experts.models import NumpyMLPAdapter, StaticMLPNet, TemporalLSTMNet
from ml.experts.vocabulary import CATEGORY_CLASSES
from ml.router.router import CATEGORIES, RouterNotLoadedError


def _create_deterministic_service(tmp_path: Path) -> SignSpeakService:
    """Build a self-contained deterministic artifact directory for API unit tests."""
    router_dir = tmp_path / "router"
    router_dir.mkdir(parents=True)

    router_net = StaticMLPNet(128, len(CATEGORIES), hidden_dim=16)
    router_adapter = NumpyMLPAdapter(router_net, classes=CATEGORIES)
    joblib.dump(router_adapter, router_dir / "model.joblib")
    (router_dir / "config.json").write_text(
        json.dumps(
            {
                "model_version": "2.0.0",
                "feature_schema_version": "2.0",
                "threshold": 0.0,
                "feature_dim": 128,
                "categories": list(CATEGORIES),
                "feature_bounds": [-1.0, 1.0],
            }
        ),
        encoding="utf-8",
    )

    dir_map = {
        "ALPHABET": ("alphabet", False, "torch_mlp", 128),
        "NUMBER": ("numbers", False, "torch_mlp", 128),
        "WORD": ("words", True, "torch_lstm", 96),
        "PHRASE": ("phrases", True, "torch_lstm", 96),
    }
    for cat, (sub, is_seq, model_type, hidden_dim) in dir_map.items():
        exp_dir = tmp_path / sub
        exp_dir.mkdir(parents=True)
        classes = CATEGORY_CLASSES[cat]
        net: torch.nn.Module = (
            TemporalLSTMNet(128, len(classes), hidden_dim=hidden_dim, num_layers=2)
            if is_seq
            else StaticMLPNet(128, len(classes), hidden_dim=hidden_dim)
        )
        torch.save(net.state_dict(), exp_dir / "model.pt")
        (exp_dir / "config.json").write_text(
            json.dumps(
                {
                    "model_version": "2.0.0",
                    "feature_schema_version": "2.0",
                    "category": cat,
                    "model_type": model_type,
                    "is_sequence": is_seq,
                    "input_dim": 128,
                    "hidden_dim": hidden_dim,
                    "num_layers": 2 if is_seq else 1,
                    "threshold": 0.0,
                    "classes": list(classes),
                }
            ),
            encoding="utf-8",
        )

    svc = SignSpeakService(artifacts_root=tmp_path)
    svc.load()
    return svc


def test_health_reports_unloaded_before_artifacts_loaded() -> None:
    svc = SignSpeakService(artifacts_root="nonexistent_artifacts")
    app = create_app(svc)
    health_route = next(r for r in app.routes if getattr(r, "path", None) == "/health")
    assert svc.router.is_loaded is False
    assert health_route.endpoint is not None


def test_predict_raises_not_loaded_when_models_not_loaded() -> None:
    svc = SignSpeakService(artifacts_root="nonexistent_artifacts")
    req = PredictRequest(static_features=[0.1] * 128)
    with pytest.raises(RouterNotLoadedError):
        svc.predict(req)


def test_predict_request_rejects_wrong_feature_length() -> None:
    with pytest.raises(ValidationError):
        PredictRequest(static_features=[0.1] * 63)


def test_predict_endpoint_returns_503_when_unloaded() -> None:
    svc = SignSpeakService(artifacts_root="nonexistent_artifacts")
    app = create_app(svc)
    predict_route = next(r for r in app.routes if getattr(r, "path", None) == "/predict")
    coro = predict_route.endpoint(PredictRequest(static_features=[0.1] * 128))
    with pytest.raises(HTTPException) as exc_info:
        try:
            coro.send(None)
        except StopIteration:
            pass
    assert exc_info.value.status_code == 503


def test_predict_end_to_end_with_loaded_service(tmp_path: Path) -> None:
    svc = _create_deterministic_service(tmp_path)
    try:
        resp = svc.predict(
            PredictRequest(
                static_features=[0.1] * 128,
                sequence_features=np.ones((24, 128), dtype=np.float32).tolist(),
            )
        )
        assert resp.accepted is True
        assert resp.category in CATEGORIES
        assert resp.label in CATEGORY_CLASSES[resp.category]
    finally:
        svc.router.close()


def test_predict_raw_hands_and_override_category(tmp_path: Path) -> None:
    svc = _create_deterministic_service(tmp_path)
    raw_hand_a = np.linspace(0.1, 0.9, num=63, dtype=np.float32).reshape(21, 3).tolist()
    raw_hand_b = np.linspace(0.2, 0.8, num=63, dtype=np.float32).reshape(21, 3).tolist()
    raw_seq = [[raw_hand_a, raw_hand_b] for _ in range(24)]
    try:
        resp = svc.predict(
            PredictRequest(
                raw_hands=[raw_hand_a, raw_hand_b],
                handedness=["Left", "Right"],
                raw_sequence_hands=raw_seq,
                override_category="WORD",
            )
        )
        assert resp.accepted is True
        assert resp.router_confidence == 1.0
        assert resp.category == "WORD"
        assert resp.label in CATEGORY_CLASSES["WORD"]
    finally:
        svc.router.close()


def test_websocket_recognize_handles_valid_payload_and_disconnect(tmp_path: Path) -> None:
    class FakeWebSocket:
        def __init__(self) -> None:
            self.accepted = False
            self.sent: list[dict] = []
            self._calls = 0

        async def accept(self) -> None:
            self.accepted = True

        async def receive_json(self) -> dict:
            self._calls += 1
            if self._calls == 1:
                return {
                    "static_features": [0.1] * 128,
                    "sequence_features": np.ones((24, 128), dtype=np.float32).tolist(),
                }
            raise WebSocketDisconnect(code=1000)

        async def send_json(self, payload: dict) -> None:
            self.sent.append(payload)

        async def close(self, code: int = 1000) -> None:
            pass

    svc = _create_deterministic_service(tmp_path)
    app = create_app(svc)
    ws_route = next(r for r in app.routes if getattr(r, "path", None) == "/ws/recognize")
    ws = FakeWebSocket()
    try:
        coro = ws_route.endpoint(ws)
        step = None
        while True:
            try:
                coro.send(step)
                step = None
            except StopIteration:
                break
        assert ws.accepted is True
        assert len(ws.sent) == 1
        assert ws.sent[0]["accepted"] is True
        assert ws.sent[0]["category"] in CATEGORIES
    finally:
        svc.router.close()


def test_predict_respects_live_min_confidence_override(tmp_path: Path) -> None:
    svc = _create_deterministic_service(tmp_path)
    try:
        resp = svc.predict(
            PredictRequest(
                static_features=[0.1] * 128,
                sequence_features=np.ones((24, 128), dtype=np.float32).tolist(),
                min_confidence=0.9999,
            )
        )
        assert resp.accepted is False
        assert resp.reason in ("low_confidence", "expert_low_confidence")
    finally:
        svc.router.close()


def test_get_classes_and_capture_demo_sample(tmp_path: Path) -> None:
    svc = _create_deterministic_service(tmp_path)
    svc.webcam_dataset_path = tmp_path / "webcam_calibration.npz"
    app = create_app(svc)

    classes_route = next(r for r in app.routes if getattr(r, "path", None) == "/classes")
    capture_route = next(r for r in app.routes if getattr(r, "path", None) == "/demo/capture")

    classes_coro = classes_route.endpoint()
    classes_resp = None
    try:
        classes_coro.send(None)
    except StopIteration as stop:
        classes_resp = stop.value
    assert set(classes_resp.keys()) == set(CATEGORIES)
    assert len(classes_resp["ALPHABET"]) == 26

    from backend.app.schemas import CaptureSampleRequest

    cap_req = CaptureSampleRequest(
        category="ALPHABET",
        label="A",
        static_features=[0.1] * 128,
        sequence_features=np.ones((24, 128), dtype=np.float32).tolist(),
    )
    cap_coro = capture_route.endpoint(cap_req)
    cap_resp = None
    try:
        cap_coro.send(None)
    except StopIteration as stop:
        cap_resp = stop.value
    assert cap_resp["saved_total"] == 1
    assert svc.webcam_dataset_path.exists()
    svc.router.close()
