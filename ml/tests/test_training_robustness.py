from __future__ import annotations

import numpy as np
import pytest
import torch

from ml.experts.models import NumpyMLPAdapter, StaticMLPNet, TorchClassifierAdapter
from ml.features.landmarks import TOTAL_FEATURE_DIM, extract_two_hand_features
from ml.preprocessing.extract_landmarks import HandDetectionFrame
from ml.preprocessing.ingest_clean_isl import detection_to_vector
from ml.training.robustness import (
    augment_two_hand_batch,
    compute_balanced_class_weights,
    synthesize_ood_two_hand_batch,
)


def _sample_vec(left_only: bool = True) -> np.ndarray:
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[0] = [0.3, 0.5, 0.0]
    for i in range(1, 21):
        pts[i] = [0.3 + 0.04 * (i % 5), 0.5 - 0.02 * i, -0.01 * i]
    if left_only:
        return extract_two_hand_features(hands=[pts], handedness=["Left"])
    pts2 = pts.copy()
    pts2[:, 0] += 0.35
    return extract_two_hand_features(hands=[pts, pts2], handedness=["Left", "Right"])


def test_augment_preserves_absent_hand_zeros_and_presence_flags() -> None:
    v1 = _sample_vec(left_only=True)
    x = np.stack([v1, v1], axis=0)
    y = np.array([0, 1], dtype=np.int64)
    rng = np.random.default_rng(7)
    x_aug, y_aug = augment_two_hand_batch(x, y, rng=rng, mirror_prob=0.5, copies=2)

    assert x_aug.shape == (6, TOTAL_FEATURE_DIM)
    assert y_aug.shape == (6,)
    assert np.allclose(x_aug[:2], x)
    # Every sample must still have binary 0/1 presence flags and zeroed missing slot
    for row in x_aug:
        lp, rp = row[126], row[127]
        assert lp in (0.0, 1.0) and rp in (0.0, 1.0)
        assert lp + rp == pytest.approx(1.0)
        if lp == 0.0:
            assert np.allclose(row[:63], 0.0)
        if rp == 0.0:
            assert np.allclose(row[63:126], 0.0)
        assert float(np.max(np.abs(row[:126]))) <= 1.0001


def test_augment_supports_sequence_tensors() -> None:
    v = _sample_vec(left_only=False)
    seq = np.repeat(v[None, :], 24, axis=0)
    x = np.stack([seq, seq], axis=0)
    y = np.array([2, 3], dtype=np.int64)
    rng = np.random.default_rng(11)
    x_aug, y_aug = augment_two_hand_batch(x, y, rng=rng, mirror_prob=0.5, copies=1)
    assert x_aug.shape == (4, 24, TOTAL_FEATURE_DIM)
    assert y_aug.shape == (4,)


def test_synthesize_ood_preserves_shape_and_bounds() -> None:
    v = _sample_vec(left_only=False)
    batch = torch.from_numpy(np.stack([v] * 8, axis=0))
    ood = synthesize_ood_two_hand_batch(batch)
    assert ood.shape == batch.shape
    assert torch.isfinite(ood).all()
    assert ood[:, :126].abs().max().item() <= 1.0001


def test_balanced_class_weights_boost_minority_and_handle_empty_class() -> None:
    y = np.array([0] * 100 + [1] * 10, dtype=np.int64)
    weights = compute_balanced_class_weights(y, num_classes=3, max_weight=5.0)
    assert weights.shape == (3,)
    assert weights[1] > weights[0]
    assert weights[2] == pytest.approx(1.0)


def test_numpy_mlp_adapter_matches_torch_classifier_adapter() -> None:
    net = StaticMLPNet(input_dim=TOTAL_FEATURE_DIM, num_classes=4, hidden_dim=64)
    torch_adapter = TorchClassifierAdapter(net, classes=["A", "B", "C", "D"], device="cpu")
    numpy_adapter = NumpyMLPAdapter(net, classes=["A", "B", "C", "D"])
    x = np.stack([_sample_vec(left_only=True), _sample_vec(left_only=False)], axis=0)
    p_torch = torch_adapter.predict_proba(x)
    p_numpy = numpy_adapter.predict_proba(x)
    assert np.allclose(p_torch, p_numpy, atol=1e-5)


def test_detection_to_vector_applies_frame_aspect_ratio() -> None:
    hand = np.zeros((21, 3), dtype=np.float32)
    hand[0] = [0.2, 0.5, 0.0]
    for i in range(1, 21):
        hand[i] = [0.2 + 0.03 * (i % 4), 0.5 - 0.02 * i, -0.01 * i]
    wide_hand = hand.copy()
    aspect = 1920.0 / 1080.0
    wide_hand[:, 0] /= aspect
    wide_hand[:, 2] /= aspect

    v_sq = detection_to_vector(HandDetectionFrame([hand], ["Right"], [0.95]), width=300, height=300)
    v_hd = detection_to_vector(HandDetectionFrame([wide_hand], ["Right"], [0.95]), width=1920, height=1080)
    assert v_sq is not None and v_hd is not None
    assert np.allclose(v_sq, v_hd, atol=1e-5)
