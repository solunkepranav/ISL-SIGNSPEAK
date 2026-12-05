from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from ml.evaluation.metrics import compute_classification_report
from ml.experts.models import StaticMLPNet
from ml.experts.selector import ExpertError, LoadedExpert
from ml.experts.vocabulary import CATEGORY_CLASSES
from ml.features.landmarks import (
    FEATURE_SCHEMA_VERSION,
    TOTAL_FEATURE_DIM,
    TWO_HAND_COORD_DIM,
    FeatureValidationError,
    extract_two_hand_features,
    normalize_two_hand_sequence,
)
from ml.router.router import CATEGORIES, Router, RouterConfigError


def _sample_hand(wrist_x: float = 0.2, offset: float = 0.05) -> np.ndarray:
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[0] = [wrist_x, 0.5, 0.0]
    for i in range(1, 21):
        pts[i] = [wrist_x + offset * (i % 5), 0.5 - 0.02 * i, -0.01 * i]
    return pts


def test_two_hand_schema_constants_match_128_features() -> None:
    assert FEATURE_SCHEMA_VERSION == "2.0"
    assert TWO_HAND_COORD_DIM == 126
    assert TOTAL_FEATURE_DIM == 128


def test_extract_two_hand_orders_by_handedness_regardless_of_mediapipe_order() -> None:
    left_hand = _sample_hand(wrist_x=0.7, offset=0.04)
    right_hand = _sample_hand(wrist_x=0.2, offset=0.08)

    # MediaPipe returns Right first, Left second
    vec_rl = extract_two_hand_features(
        hands=[right_hand, left_hand],
        handedness=["Right", "Left"],
    )
    vec_lr = extract_two_hand_features(
        hands=[left_hand, right_hand],
        handedness=["Left", "Right"],
    )

    assert vec_rl.shape == (128,)
    assert np.allclose(vec_rl, vec_lr)
    assert vec_rl[126] == pytest.approx(1.0)
    assert vec_rl[127] == pytest.approx(1.0)


def test_extract_two_hand_deterministic_fallback_without_handedness() -> None:
    leftmost = _sample_hand(wrist_x=0.15, offset=0.03)
    rightmost = _sample_hand(wrist_x=0.75, offset=0.09)

    vec_a = extract_two_hand_features(hands=[rightmost, leftmost], handedness=None)
    vec_b = extract_two_hand_features(hands=[leftmost, rightmost], handedness=None)

    assert np.allclose(vec_a, vec_b)
    assert vec_a[126] == pytest.approx(1.0)
    assert vec_a[127] == pytest.approx(1.0)


def test_extract_one_hand_pads_missing_hand_with_zeros_and_sets_presence_flag() -> None:
    only_left = _sample_hand(wrist_x=0.3, offset=0.05)
    vec = extract_two_hand_features(hands=[only_left], handedness=["Left"])

    assert vec.shape == (128,)
    assert vec[126] == pytest.approx(1.0)
    assert vec[127] == pytest.approx(0.0)
    assert np.allclose(vec[63:126], 0.0)
    assert float(np.max(np.abs(vec[0:63]))) > 0.0


def test_extract_distinguishes_missing_hand_from_detected_zero_coord_hand() -> None:
    zero_hand = np.zeros((21, 3), dtype=np.float32)
    vec = extract_two_hand_features(hands=[zero_hand], handedness=["Right"])

    assert np.allclose(vec[:126], 0.0)
    assert vec[126] == pytest.approx(0.0)
    assert vec[127] == pytest.approx(1.0)


def test_extract_no_hand_rejects_static_and_allows_optional_empty_frame() -> None:
    with pytest.raises(FeatureValidationError):
        extract_two_hand_features(hands=[], handedness=[])

    empty_ok = extract_two_hand_features(hands=[], handedness=[], allow_empty=True)
    assert empty_ok.shape == (128,)
    assert np.allclose(empty_ok, 0.0)


def test_extract_rejects_nan_and_inf_in_either_hand() -> None:
    h1 = _sample_hand(0.2)
    h2 = _sample_hand(0.7)
    h2[4, 1] = np.nan
    with pytest.raises(FeatureValidationError):
        extract_two_hand_features(hands=[h1, h2], handedness=["Left", "Right"])

    h2[4, 1] = np.inf
    with pytest.raises(FeatureValidationError):
        extract_two_hand_features(hands=[h1, h2], handedness=["Left", "Right"])


def test_normalize_two_hand_sequence_rejects_all_empty_and_resamples_valid() -> None:
    empty_frames = [np.zeros((128,), dtype=np.float32) for _ in range(5)]
    with pytest.raises(FeatureValidationError):
        normalize_two_hand_sequence(empty_frames, target_length=24)

    valid = extract_two_hand_features(hands=[_sample_hand(0.5)], handedness=["Right"])
    seq = normalize_two_hand_sequence([empty_frames[0], valid, valid], target_length=24)
    assert seq.shape == (24, 128)


def test_router_rejects_old_63_feature_artifact_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_path = tmp_path / "model.joblib"
    config_path = tmp_path / "config.json"
    model_path.write_bytes(b"placeholder")
    config_path.write_text(
        json.dumps(
            {
                "threshold": 0.60,
                "feature_dim": 63,
                "categories": list(CATEGORIES),
            }
        ),
        encoding="utf-8",
    )
    mock_model = MagicMock()
    mock_model.classes_ = np.array(list(CATEGORIES))
    monkeypatch.setattr("joblib.load", lambda _p: mock_model)

    router = Router()
    with pytest.raises(RouterConfigError, match="128|schema"):
        router.load(model_path, config_path)


def test_expert_rejects_old_63_feature_artifact_config(tmp_path: Path) -> None:
    net = StaticMLPNet(input_dim=63, num_classes=26, hidden_dim=32)
    torch.save(net.state_dict(), tmp_path / "model.pt")
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "category": "ALPHABET",
                "model_type": "torch_mlp",
                "is_sequence": False,
                "input_dim": 63,
                "hidden_dim": 32,
                "threshold": 0.5,
                "classes": list(CATEGORY_CLASSES["ALPHABET"]),
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ExpertError, match="128|schema"):
        LoadedExpert.from_artifacts("ALPHABET", tmp_path, prefer_cuda=False)


def test_classification_report_includes_macro_precision_recall_f1() -> None:
    report = compute_classification_report(
        ["A", "B", "A"], ["A", "A", "B"], labels=["A", "B"]
    )
    assert "macro_precision" in report
    assert "macro_recall" in report
    assert "macro_f1" in report
    assert report["macro_precision"] == pytest.approx(0.25)


def test_extract_two_hand_aspect_ratio_invariance() -> None:
    square_hand = _sample_hand(wrist_x=0.3, offset=0.05)
    # Simulate the exact same physical hand captured in a 4:3 (640x480) frame:
    # MediaPipe divides x and z by width, so relative x/z shrink by 3/4 vs 1:1 square frame.
    aspect = 640.0 / 480.0
    wide_hand = square_hand.copy()
    wide_hand[:, 0] = square_hand[:, 0] / aspect
    wide_hand[:, 2] = square_hand[:, 2] / aspect

    vec_square = extract_two_hand_features(
        hands=[square_hand], handedness=["Right"], aspect_ratio=1.0
    )
    vec_wide = extract_two_hand_features(
        hands=[wide_hand], handedness=["Right"], aspect_ratio=aspect
    )
    assert np.allclose(vec_square, vec_wide, atol=1e-5)

    with pytest.raises(FeatureValidationError):
        extract_two_hand_features(hands=[square_hand], handedness=["Right"], aspect_ratio=0.0)

