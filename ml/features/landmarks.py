from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

FEATURE_SCHEMA_VERSION = "2.0"
LANDMARK_COUNT = 21
LANDMARK_DIMS = 3
SINGLE_HAND_DIM = LANDMARK_COUNT * LANDMARK_DIMS  # 63
TWO_HAND_COORD_DIM = 2 * SINGLE_HAND_DIM  # 126
PRESENCE_DIM = 2
TOTAL_FEATURE_DIM = TWO_HAND_COORD_DIM + PRESENCE_DIM  # 128
STATIC_FEATURE_DIM = TOTAL_FEATURE_DIM


class FeatureValidationError(ValueError):
    """Raised when landmark coordinates or sequences are malformed."""


def _coerce_single_hand(landmarks: Any) -> np.ndarray:
    arr = np.asarray(landmarks, dtype=np.float32)
    if arr.shape == (SINGLE_HAND_DIM,):
        pts = arr.reshape(LANDMARK_COUNT, LANDMARK_DIMS)
    elif arr.shape == (LANDMARK_COUNT, LANDMARK_DIMS):
        pts = arr
    else:
        raise FeatureValidationError(
            f"Expected hand landmarks shape (21, 3) or (63,), got {arr.shape}."
        )
    if not np.all(np.isfinite(pts)):
        raise FeatureValidationError("Landmark array contains NaN or Inf values.")
    return pts


def normalize_hand_landmarks(
    landmarks: np.ndarray,
    *,
    aspect_ratio: float = 1.0,
) -> np.ndarray:
    """Wrist-center and isotropically scale-normalize 21x3 landmarks into [-1.0, 1.0]."""
    if not isinstance(aspect_ratio, (int, float)) or isinstance(aspect_ratio, bool) or not np.isfinite(aspect_ratio) or aspect_ratio <= 0.0:
        raise FeatureValidationError(f"aspect_ratio must be a finite positive float, got {aspect_ratio!r}.")
    pts = _coerce_single_hand(landmarks).copy()
    if aspect_ratio != 1.0:
        scale_x = float(aspect_ratio)
        pts[:, 0] *= scale_x
        pts[:, 2] *= scale_x
    centered = pts - pts[0:1, :]
    max_abs = float(np.max(np.abs(centered)))
    if max_abs > 1e-6:
        normalized = centered / max_abs
    else:
        normalized = np.zeros_like(centered)
    return np.clip(normalized.reshape(SINGLE_HAND_DIM), -1.0, 1.0).astype(np.float32)


def order_two_hands(
    hands: Sequence[Any],
    handedness: Sequence[str] | None = None,
    confidences: Sequence[float] | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """
    Assign up to two detected hands deterministically into `(left_hand, right_hand)`.

    Ordering rules:
    1. Use MediaPipe `handedness` ("Left" -> left slot, "Right" -> right slot) when provided
       and aligned with `hands`. Duplicate labels resolve by highest confidence into the
       labeled slot and the second hand into the remaining open slot.
    2. Fallback when `handedness` is unavailable/unreliable:
       - 2 hands: sort by wrist x-coordinate ascending (tie-break wrist y ascending).
       - 1 hand: place deterministically in the right-hand slot.
    """
    if not hands:
        return None, None

    coerced = [_coerce_single_hand(h) for h in hands]
    if len(coerced) > 2:
        if confidences is not None and len(confidences) == len(coerced):
            top_idx = sorted(
                range(len(coerced)), key=lambda i: float(confidences[i]), reverse=True
            )[:2]
            coerced = [coerced[i] for i in top_idx]
            if handedness is not None and len(handedness) >= max(top_idx) + 1:
                handedness = [handedness[i] for i in top_idx]
            confidences = [confidences[i] for i in top_idx]
        else:
            coerced = coerced[:2]
            if handedness is not None:
                handedness = handedness[:2]

    if handedness is not None and len(handedness) == len(coerced):
        labels = [str(lbl).strip().lower() for lbl in handedness]
        if all(lbl in ("left", "right") for lbl in labels):
            if len(coerced) == 1:
                return (coerced[0], None) if labels[0] == "left" else (None, coerced[0])

            if labels[0] != labels[1]:
                return (
                    (coerced[0], coerced[1])
                    if labels[0] == "left"
                    else (coerced[1], coerced[0])
                )

            # Duplicate label reported by MediaPipe: pick higher confidence for that slot
            confs = (
                [float(c) for c in confidences]
                if confidences is not None and len(confidences) == 2
                else [1.0, 0.5]
            )
            primary = 0 if confs[0] >= confs[1] else 1
            secondary = 1 - primary
            if labels[primary] == "left":
                return coerced[primary], coerced[secondary]
            return coerced[secondary], coerced[primary]

    # Deterministic fallback without valid handedness
    if len(coerced) == 1:
        return None, coerced[0]
    ordered = sorted(coerced, key=lambda pts: (float(pts[0, 0]), float(pts[0, 1])))
    return ordered[0], ordered[1]


def extract_two_hand_features(
    hands: Sequence[Any] | None = None,
    handedness: Sequence[str] | None = None,
    confidences: Sequence[float] | None = None,
    *,
    left_hand: Any | None = None,
    right_hand: Any | None = None,
    allow_empty: bool = False,
    aspect_ratio: float = 1.0,
) -> np.ndarray:
    """
    Build a 128-dim two-hand feature vector:
    [0:63] left hand normalized coords (zeros if missing),
    [63:126] right hand normalized coords (zeros if missing),
    [126] left_present (0.0 or 1.0), [127] right_present (0.0 or 1.0).
    """
    if not isinstance(aspect_ratio, (int, float)) or isinstance(aspect_ratio, bool) or not np.isfinite(aspect_ratio) or aspect_ratio <= 0.0:
        raise FeatureValidationError(f"aspect_ratio must be a finite positive float, got {aspect_ratio!r}.")
    if left_hand is not None or right_hand is not None:
        left_pts = _coerce_single_hand(left_hand) if left_hand is not None else None
        right_pts = _coerce_single_hand(right_hand) if right_hand is not None else None
    else:
        left_pts, right_pts = order_two_hands(
            hands or [], handedness=handedness, confidences=confidences
        )

    if left_pts is None and right_pts is None:
        if allow_empty:
            return np.zeros((TOTAL_FEATURE_DIM,), dtype=np.float32)
        raise FeatureValidationError("At least one hand must be detected.")

    out = np.zeros((TOTAL_FEATURE_DIM,), dtype=np.float32)
    if left_pts is not None:
        out[0:SINGLE_HAND_DIM] = normalize_hand_landmarks(left_pts, aspect_ratio=aspect_ratio)
        out[TWO_HAND_COORD_DIM] = 1.0
    if right_pts is not None:
        out[SINGLE_HAND_DIM:TWO_HAND_COORD_DIM] = normalize_hand_landmarks(
            right_pts, aspect_ratio=aspect_ratio
        )
        out[TWO_HAND_COORD_DIM + 1] = 1.0
    return out


def normalize_two_hand_sequence(
    sequence: np.ndarray | Sequence[np.ndarray],
    target_length: int = 24,
) -> np.ndarray:
    """Validate and resample/pad a (T, 128) two-hand feature sequence to (target_length, 128)."""
    if target_length <= 0:
        raise FeatureValidationError("target_length must be positive.")
    arr = np.asarray(sequence, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != TOTAL_FEATURE_DIM or arr.shape[0] == 0:
        raise FeatureValidationError(
            f"Expected sequence shape (T, {TOTAL_FEATURE_DIM}), got {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise FeatureValidationError("Sequence contains NaN or Inf values.")

    presence = arr[:, TWO_HAND_COORD_DIM:TOTAL_FEATURE_DIM]
    if not np.any(presence > 0.5):
        raise FeatureValidationError("Sequence must contain at least one frame with a detected hand.")

    clipped = np.clip(arr, -1.0, 1.0).astype(np.float32)
    t_len = clipped.shape[0]
    if t_len == target_length:
        return clipped
    if t_len > target_length:
        indices = np.linspace(0, t_len - 1, num=target_length, dtype=int)
        return clipped[indices]

    pad_count = target_length - t_len
    pad = np.repeat(clipped[-1:], pad_count, axis=0)
    return np.concatenate([clipped, pad], axis=0)


def summarize_sequence_for_router(sequence: np.ndarray) -> np.ndarray:
    """
    Collapse a normalized (T, 128) two-hand sequence into a (128,) static summary vector.

    Each hand's coordinates are averaged only across frames where that hand was present,
    avoiding zero-padding dilution, and presence flags are set if detected in any frame.
    """
    arr = np.asarray(sequence, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != TOTAL_FEATURE_DIM or arr.shape[0] == 0:
        raise FeatureValidationError(
            f"Expected normalized sequence shape (T, {TOTAL_FEATURE_DIM}), got {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise FeatureValidationError("Sequence contains NaN or Inf values.")

    out = np.zeros((TOTAL_FEATURE_DIM,), dtype=np.float32)
    left_mask = arr[:, TWO_HAND_COORD_DIM] > 0.5
    right_mask = arr[:, TWO_HAND_COORD_DIM + 1] > 0.5
    if np.any(left_mask):
        out[0:SINGLE_HAND_DIM] = np.mean(arr[left_mask, 0:SINGLE_HAND_DIM], axis=0)
        out[TWO_HAND_COORD_DIM] = 1.0
    if np.any(right_mask):
        out[SINGLE_HAND_DIM:TWO_HAND_COORD_DIM] = np.mean(
            arr[right_mask, SINGLE_HAND_DIM:TWO_HAND_COORD_DIM], axis=0
        )
        out[TWO_HAND_COORD_DIM + 1] = 1.0
    return np.clip(out, -1.0, 1.0).astype(np.float32)
