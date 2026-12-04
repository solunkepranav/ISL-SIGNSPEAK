from __future__ import annotations

import json
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import joblib
import numpy as np

from ml.features.landmarks import FEATURE_SCHEMA_VERSION, TOTAL_FEATURE_DIM

CATEGORIES: tuple[str, ...] = ("ALPHABET", "NUMBER", "WORD", "PHRASE")
_VALID_CATEGORIES_SET: frozenset[str] = frozenset(CATEGORIES)
_MAX_RAW_ELEMENTS: int = 1_000_000


class RouterInputError(ValueError):
    """Raised when input features fail type, shape, range, or finiteness validation."""


class RouterConfigError(ValueError):
    """Raised when router configuration JSON or artifact paths are invalid."""


class RouterArtifactError(RuntimeError):
    """Raised when model or config files are missing, unreadable, or corrupted."""


class RouterNotLoadedError(RuntimeError):
    """Raised when routing is attempted before loading router artifacts."""


class RouterPredictionError(RuntimeError):
    """Raised when the underlying classifier produces invalid classes or probabilities."""


class RouterInferenceError(RuntimeError):
    """Raised when the underlying classifier fails during inference."""


class RouterTimeoutError(TimeoutError):
    """Raised when router inference exceeds the configured timeout budget."""


@dataclass(frozen=True)
class RoutingResult:
    """Structured result emitted by the Router without invoking any expert."""

    accepted: bool
    category: str | None
    confidence: float
    reason: str | None = None


@dataclass(frozen=True)
class _RouterState:
    model: Any
    threshold: float
    feature_dim: int
    categories: tuple[str, ...]
    feature_bounds: tuple[float, float]


def _validate_artifact_path(path: str | Path, kind: str) -> Path:
    if not isinstance(path, (str, Path)):
        raise RouterConfigError(f"{kind} path must be a str or Path.")
    raw = str(path)
    if not raw or "\x00" in raw:
        raise RouterConfigError(f"Invalid {kind} path: empty or contains null byte.")
    candidate = Path(raw)
    if ".." in candidate.parts:
        raise RouterConfigError(
            f"Invalid {kind} path '{raw}': parent traversal '..' is not allowed."
        )
    return candidate


def _parse_config(config_path: Path) -> tuple[float, int, tuple[str, ...], tuple[float, float]]:
    if not config_path.exists() or not config_path.is_file():
        raise RouterArtifactError(f"Router config file not found: {config_path}")
    try:
        raw_text = config_path.read_text(encoding="utf-8")
        payload = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RouterConfigError(f"Malformed router config JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise RouterConfigError("Router config root must be a JSON object.")

    for required_key in ("threshold", "feature_dim", "categories"):
        if required_key not in payload:
            raise RouterConfigError(f"Missing required router config field: '{required_key}'.")

    threshold = payload["threshold"]
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(float(threshold))
        or not (0.0 <= float(threshold) <= 1.0)
    ):
        raise RouterConfigError(
            f"Config 'threshold' must be a finite number in [0.0, 1.0], got {threshold!r}."
        )

    feature_dim = payload["feature_dim"]
    if isinstance(feature_dim, bool) or not isinstance(feature_dim, int) or feature_dim <= 0:
        raise RouterConfigError(
            f"Config 'feature_dim' must be a positive integer, got {feature_dim!r}."
        )
    if feature_dim != TOTAL_FEATURE_DIM:
        raise RouterConfigError(
            f"Incompatible router feature_dim {feature_dim}; expected {TOTAL_FEATURE_DIM} "
            f"(feature schema v{FEATURE_SCHEMA_VERSION}). Retrain or upgrade router artifacts."
        )
    schema_ver = payload.get("feature_schema_version")
    if schema_ver is not None and str(schema_ver) != FEATURE_SCHEMA_VERSION:
        raise RouterConfigError(
            f"Incompatible router feature_schema_version {schema_ver!r}; "
            f"expected {FEATURE_SCHEMA_VERSION!r}."
        )

    categories_raw = payload["categories"]
    if not isinstance(categories_raw, list) or not categories_raw:
        raise RouterConfigError("Config 'categories' must be a non-empty list.")
    categories: list[str] = []
    for item in categories_raw:
        if not isinstance(item, str) or item not in _VALID_CATEGORIES_SET:
            raise RouterConfigError(
                f"Invalid category {item!r} in config; allowed: {CATEGORIES}."
            )
        if item not in categories:
            categories.append(item)

    bounds_raw = payload.get("feature_bounds", [-1.0, 1.0])
    if (
        not isinstance(bounds_raw, list)
        or len(bounds_raw) != 2
        or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in bounds_raw)
    ):
        raise RouterConfigError("Config 'feature_bounds' must be a [min, max] numeric pair.")
    low, high = float(bounds_raw[0]), float(bounds_raw[1])
    if not (math.isfinite(low) and math.isfinite(high)) or low >= high:
        raise RouterConfigError("Config 'feature_bounds' must satisfy finite low < high.")

    return float(threshold), int(feature_dim), tuple(categories), (low, high)


def _load_model_artifact(model_path: Path, expected_dim: int) -> Any:
    if not model_path.exists() or not model_path.is_file():
        raise RouterArtifactError(f"Router model file not found: {model_path}")
    try:
        model = joblib.load(model_path)
    except Exception as exc:
        raise RouterArtifactError(f"Failed to load router model '{model_path}': {exc}") from exc

    if not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
        raise RouterArtifactError(
            "Loaded router model must expose 'predict_proba' and 'classes_'."
        )
    n_features = getattr(model, "n_features_in_", None)
    if isinstance(n_features, (int, np.integer)) and int(n_features) != expected_dim:
        raise RouterArtifactError(
            f"Router model expects {n_features} features, incompatible with schema dim {expected_dim}."
        )
    return model


class Router:
    """Learned hard-gating router that selects one of the four ISL categories."""

    def __init__(self, timeout_seconds: float = 1.0) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        self.timeout_seconds = float(timeout_seconds)
        self._lock = threading.RLock()
        self._state: _RouterState | None = None
        self._executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="isl-router")

    def close(self) -> None:
        """Shut down the inference worker pool cleanly."""
        self._executor.shutdown(wait=True)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._state is not None

    @property
    def threshold(self) -> float:
        with self._lock:
            if self._state is None:
                raise RouterNotLoadedError("Router is not loaded.")
            return self._state.threshold

    @property
    def categories(self) -> tuple[str, ...]:
        with self._lock:
            if self._state is None:
                raise RouterNotLoadedError("Router is not loaded.")
            return self._state.categories

    def load(self, model_path: str | Path, config_path: str | Path) -> None:
        """Load and validate model + config atomically; preserve prior state on failure."""
        validated_model_path = _validate_artifact_path(model_path, "model")
        validated_config_path = _validate_artifact_path(config_path, "config")

        threshold, feature_dim, categories, bounds = _parse_config(validated_config_path)
        model = _load_model_artifact(validated_model_path, expected_dim=feature_dim)

        new_state = _RouterState(
            model=model,
            threshold=threshold,
            feature_dim=feature_dim,
            categories=categories,
            feature_bounds=bounds,
        )
        with self._lock:
            self._state = new_state

    def route(self, features: Any) -> RoutingResult:
        """Classify normalized features into a high-level category or reject low confidence."""
        with self._lock:
            state = self._state
        if state is None:
            raise RouterNotLoadedError("Router must be loaded before calling route().")

        prepared = self._validate_and_prepare_features(
            features,
            expected_dim=state.feature_dim,
            bounds=state.feature_bounds,
        )
        probs, classes = self._run_inference(state.model, prepared)
        return self._interpret_prediction(probs, classes, state.threshold)

    @staticmethod
    def _validate_and_prepare_features(
        features: Any,
        expected_dim: int,
        bounds: tuple[float, float],
    ) -> np.ndarray:
        if features is None or isinstance(features, (str, bytes, bytearray, dict, set, bool)):
            raise RouterInputError(
                f"Unsupported input type {type(features).__name__}; expected numeric array."
            )
        if isinstance(features, (int, float, np.number)):
            raise RouterInputError("Scalar input is invalid; expected 1D or (1, D) feature array.")

        if isinstance(features, np.ndarray):
            if features.size > _MAX_RAW_ELEMENTS:
                raise RouterInputError(
                    f"Input array too large ({features.size} elements); max allowed is {_MAX_RAW_ELEMENTS}."
                )
            arr = features
        else:
            if hasattr(features, "__len__") and len(features) > _MAX_RAW_ELEMENTS:
                raise RouterInputError("Input sequence exceeds maximum allowed length.")
            try:
                arr = np.asarray(features)
            except Exception as exc:
                raise RouterInputError(f"Could not convert input to numeric array: {exc}") from exc

        if arr.size == 0:
            raise RouterInputError("Empty feature array is not allowed.")
        if arr.dtype == object or arr.dtype.kind not in ("f", "i", "u"):
            raise RouterInputError(f"Feature array must be numeric, got dtype {arr.dtype}.")

        if arr.ndim == 1:
            if arr.shape[0] != expected_dim:
                raise RouterInputError(
                    f"Expected feature vector of length {expected_dim}, got shape {arr.shape}."
                )
            prepared = arr.astype(np.float32, copy=False).reshape(1, expected_dim)
        elif arr.ndim == 2:
            if arr.shape != (1, expected_dim):
                raise RouterInputError(
                    f"Expected single-sample shape (1, {expected_dim}), got {arr.shape}."
                )
            prepared = arr.astype(np.float32, copy=False)
        else:
            raise RouterInputError(
                f"Expected 1D or 2D single-sample array, got {arr.ndim}D shape {arr.shape}."
            )

        if not np.all(np.isfinite(prepared)):
            raise RouterInputError("Feature vector contains NaN or infinite values.")

        low, high = bounds
        if float(np.min(prepared)) < low or float(np.max(prepared)) > high:
            raise RouterInputError(
                f"Feature values must be normalized within [{low}, {high}]."
            )
        return prepared

    def _run_inference(self, model: Any, prepared: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        def _call() -> tuple[np.ndarray, np.ndarray]:
            probs = np.asarray(model.predict_proba(prepared), dtype=np.float64)
            classes = np.asarray(model.classes_)
            return probs, classes

        future = self._executor.submit(_call)
        try:
            return future.result(timeout=self.timeout_seconds)
        except FuturesTimeoutError as exc:
            future.cancel()
            raise RouterTimeoutError(
                f"Router inference exceeded timeout of {self.timeout_seconds:.3f}s."
            ) from exc
        except Exception as exc:
            raise RouterInferenceError(f"Router model inference failed: {exc}") from exc

    @staticmethod
    def _interpret_prediction(
        probs: np.ndarray,
        classes: np.ndarray,
        threshold: float,
    ) -> RoutingResult:
        if probs.ndim != 2 or probs.shape[0] != 1 or probs.shape[1] == 0:
            raise RouterPredictionError(f"Invalid probability output shape: {probs.shape}.")
        row = probs[0]
        if classes.ndim != 1 or len(classes) != len(row):
            raise RouterPredictionError(
                f"Mismatch between classes ({len(classes)}) and probabilities ({len(row)})."
            )
        if not np.all(np.isfinite(row)) or float(np.min(row)) < 0.0:
            raise RouterPredictionError("Model returned non-finite or negative probabilities.")

        total = float(np.sum(row))
        if not math.isclose(total, 1.0, rel_tol=1e-3, abs_tol=1e-3):
            raise RouterPredictionError(
                f"Predicted probabilities must sum to 1.0, got {total:.6f}."
            )

        for label in classes:
            if str(label) not in _VALID_CATEGORIES_SET:
                raise RouterPredictionError(
                    f"Model emitted unknown or fine-grained label {label!r}; expected {CATEGORIES}."
                )

        best_idx = int(np.argmax(row))
        confidence = float(row[best_idx])
        best_category = str(classes[best_idx])

        if confidence < threshold:
            return RoutingResult(
                accepted=False,
                category=None,
                confidence=confidence,
                reason="low_confidence",
            )

        return RoutingResult(
            accepted=True,
            category=best_category,
            confidence=confidence,
            reason=None,
        )
