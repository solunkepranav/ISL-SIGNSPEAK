from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch

from ml.experts.models import (
    StaticMLPNet,
    TemporalLSTMNet,
    TorchClassifierAdapter,
    get_device,
)
from ml.experts.vocabulary import CATEGORY_CLASSES
from ml.features.landmarks import FEATURE_SCHEMA_VERSION, TOTAL_FEATURE_DIM
from ml.router.router import CATEGORIES, RoutingResult


class ExpertError(RuntimeError):
    """Base error for expert loading or inference."""


@dataclass(frozen=True)
class ExpertPrediction:
    """Final MoE prediction combining routing decision and selected expert output."""

    accepted: bool
    category: str | None
    label: str | None
    router_confidence: float
    expert_confidence: float | None
    reason: str | None = None


class LoadedExpert:
    """Single specialized expert with its own label map and confidence threshold."""

    def __init__(
        self,
        category: str,
        model: Any,
        classes: tuple[str, ...],
        threshold: float,
        is_sequence: bool,
    ) -> None:
        self.category = category
        self.model = model
        self.classes = classes
        self.threshold = threshold
        self.is_sequence = is_sequence

    @classmethod
    def from_artifacts(
        cls,
        category: str,
        artifact_dir: str | Path,
        prefer_cuda: bool = True,
    ) -> LoadedExpert:
        if category not in CATEGORY_CLASSES:
            raise ExpertError(f"Unknown expert category: {category!r}.")
        base = Path(artifact_dir)
        config_path = base / "config.json"
        if not config_path.exists():
            raise ExpertError(f"Missing expert config: {config_path}")
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        classes = tuple(cfg["classes"])
        expected = set(CATEGORY_CLASSES[category])
        if set(classes) != expected:
            raise ExpertError(
                f"Expert '{category}' classes mismatch expected vocabulary."
            )
        threshold = float(cfg["threshold"])
        if not (0.0 <= threshold <= 1.0) or not math.isfinite(threshold):
            raise ExpertError(f"Invalid expert threshold: {threshold!r}")
        model_type = cfg["model_type"]
        is_sequence = bool(cfg.get("is_sequence", False))
        input_dim = cfg.get("input_dim")
        if isinstance(input_dim, bool) or not isinstance(input_dim, int) or input_dim != TOTAL_FEATURE_DIM:
            raise ExpertError(
                f"Expert '{category}' input_dim={input_dim!r} is incompatible with "
                f"feature schema v{FEATURE_SCHEMA_VERSION} ({TOTAL_FEATURE_DIM} features)."
            )
        schema_ver = cfg.get("feature_schema_version")
        if schema_ver is not None and str(schema_ver) != FEATURE_SCHEMA_VERSION:
            raise ExpertError(
                f"Expert '{category}' feature_schema_version={schema_ver!r} is incompatible "
                f"with expected {FEATURE_SCHEMA_VERSION!r}."
            )

        if model_type in ("torch_mlp", "torch_lstm"):
            weights_path = base / "model.pt"
            if not weights_path.exists():
                raise ExpertError(f"Missing PyTorch weights: {weights_path}")
            device = get_device(prefer_cuda=prefer_cuda)
            if model_type == "torch_mlp":
                net: torch.nn.Module = StaticMLPNet(
                    input_dim=int(cfg["input_dim"]),
                    num_classes=len(classes),
                    hidden_dim=int(cfg.get("hidden_dim", 128)),
                )
            else:
                net = TemporalLSTMNet(
                    input_dim=int(cfg["input_dim"]),
                    num_classes=len(classes),
                    hidden_dim=int(cfg.get("hidden_dim", 96)),
                    num_layers=int(cfg.get("num_layers", 2)),
                )
            state_dict = torch.load(weights_path, map_location=device, weights_only=True)
            net.load_state_dict(state_dict)
            model: Any = TorchClassifierAdapter(net, classes=classes, device=device)
        elif model_type == "sklearn":
            joblib_path = base / "model.joblib"
            if not joblib_path.exists():
                raise ExpertError(f"Missing sklearn model: {joblib_path}")
            model = joblib.load(joblib_path)
        else:
            raise ExpertError(f"Unsupported expert model_type: {model_type!r}")

        return cls(
            category=category,
            model=model,
            classes=classes,
            threshold=threshold,
            is_sequence=is_sequence,
        )

    def predict(self, features: np.ndarray) -> tuple[str, float]:
        arr = np.asarray(features, dtype=np.float32)
        if self.is_sequence:
            if arr.ndim == 2:
                arr = arr[np.newaxis, ...]
            elif arr.ndim != 3 or arr.shape[0] != 1:
                raise ExpertError(
                    f"Sequence expert '{self.category}' expected shape (T, D) or (1, T, D), got {arr.shape}."
                )
        else:
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            elif arr.ndim != 2 or arr.shape[0] != 1:
                raise ExpertError(
                    f"Static expert '{self.category}' expected shape (D,) or (1, D), got {arr.shape}."
                )

        if not np.all(np.isfinite(arr)):
            raise ExpertError("Expert received non-finite features.")

        probs = np.asarray(self.model.predict_proba(arr), dtype=np.float64)
        if probs.ndim != 2 or probs.shape[0] != 1 or probs.shape[1] != len(self.classes):
            raise ExpertError(f"Invalid probability shape from expert '{self.category}': {probs.shape}.")
        row = probs[0]
        idx = int(np.argmax(row))
        label = str(self.model.classes_[idx]) if hasattr(self.model, "classes_") else self.classes[idx]
        if label not in CATEGORY_CLASSES[self.category]:
            raise ExpertError(f"Expert '{self.category}' predicted out-of-vocabulary label {label!r}.")
        return label, float(row[idx])


class ExpertSelector:
    """Dispatches accepted router decisions to the single matching expert."""

    def __init__(self, experts: dict[str, LoadedExpert]) -> None:
        self.experts = dict(experts)

    def select_and_predict(
        self,
        routing: RoutingResult,
        static_features: np.ndarray,
        sequence_features: np.ndarray | None = None,
        override_category: str | None = None,
    ) -> ExpertPrediction:
        if override_category is not None:
            if override_category not in CATEGORIES:
                return ExpertPrediction(
                    accepted=False,
                    category=None,
                    label=None,
                    router_confidence=routing.confidence,
                    expert_confidence=None,
                    reason="invalid_override_category",
                )
            chosen_category = override_category
            router_conf = 1.0
        else:
            if not routing.accepted or routing.category is None:
                return ExpertPrediction(
                    accepted=False,
                    category=None,
                    label=None,
                    router_confidence=routing.confidence,
                    expert_confidence=None,
                    reason=routing.reason or "router_rejected",
                )
            if routing.category not in CATEGORIES:
                return ExpertPrediction(
                    accepted=False,
                    category=None,
                    label=None,
                    router_confidence=routing.confidence,
                    expert_confidence=None,
                    reason="invalid_router_category",
                )
            chosen_category = routing.category
            router_conf = routing.confidence

        expert = self.experts.get(chosen_category)
        if expert is None:
            return ExpertPrediction(
                accepted=False,
                category=chosen_category,
                label=None,
                router_confidence=router_conf,
                expert_confidence=None,
                reason="expert_unavailable",
            )

        expert_input = (
            sequence_features
            if expert.is_sequence and sequence_features is not None
            else static_features
        )
        try:
            label, expert_conf = expert.predict(expert_input)
        except (ExpertError, RuntimeError, ValueError, TypeError):
            return ExpertPrediction(
                accepted=False,
                category=chosen_category,
                label=None,
                router_confidence=router_conf,
                expert_confidence=None,
                reason="expert_inference_failed",
            )

        if expert_conf < expert.threshold:
            return ExpertPrediction(
                accepted=False,
                category=chosen_category,
                label=None,
                router_confidence=router_conf,
                expert_confidence=expert_conf,
                reason="expert_low_confidence",
            )

        return ExpertPrediction(
            accepted=True,
            category=chosen_category,
            label=label,
            router_confidence=router_conf,
            expert_confidence=expert_conf,
            reason=None,
        )
