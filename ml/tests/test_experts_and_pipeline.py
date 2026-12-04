from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from ml.data.dataset import (
    DatasetValidationError,
    ISLSample,
    assert_no_split_leakage,
    generate_synthetic_isl_dataset,
    load_dataset_npz,
    save_dataset_npz,
    split_by_signer,
    validate_samples,
)
from ml.evaluation.metrics import (
    calibrate_confidence_threshold,
    compute_classification_report,
)
from ml.experts.models import (
    NumpyMLPAdapter,
    StaticMLPNet,
    TemporalLSTMNet,
    TorchClassifierAdapter,
)
from ml.experts.selector import ExpertSelector, LoadedExpert
from ml.experts.vocabulary import ALL_CLASSES, CATEGORY_CLASSES
from ml.features.landmarks import (
    FeatureValidationError,
    extract_two_hand_features,
    normalize_hand_landmarks,
    normalize_two_hand_sequence,
    summarize_sequence_for_router,
)
from ml.features.sentence import SentenceBuilder
from ml.preprocessing.extract_landmarks import extract_dataset_from_directory
from ml.router.router import CATEGORIES, RoutingResult


def test_vocabulary_counts_match_61_classes() -> None:
    assert len(CATEGORY_CLASSES["ALPHABET"]) == 26
    assert len(CATEGORY_CLASSES["NUMBER"]) == 10
    assert len(CATEGORY_CLASSES["WORD"]) == 15
    assert len(CATEGORY_CLASSES["PHRASE"]) == 10
    assert len(ALL_CLASSES) == 61


def test_normalize_hand_landmarks_centers_wrist_and_bounds() -> None:
    pts = np.linspace(10.0, 200.0, num=63, dtype=np.float32).reshape(21, 3)
    norm = normalize_hand_landmarks(pts)
    assert norm.shape == (63,)
    assert np.allclose(norm[:3], 0.0)
    assert float(np.min(norm)) >= -1.0
    assert float(np.max(norm)) <= 1.0


def test_normalize_hand_landmarks_rejects_nan() -> None:
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[3, 1] = np.nan
    with pytest.raises(FeatureValidationError):
        normalize_hand_landmarks(pts)


def test_normalize_sequence_resamples_and_pads() -> None:
    single = extract_two_hand_features(
        hands=[np.linspace(0.1, 0.9, num=63, dtype=np.float32).reshape(21, 3)],
        handedness=["Right"],
    )
    short_seq = np.repeat(single[None, :], 10, axis=0)
    padded = normalize_two_hand_sequence(short_seq, target_length=24)
    assert padded.shape == (24, 128)
    summary = summarize_sequence_for_router(padded)
    assert summary.shape == (128,)
    assert summary[127] == pytest.approx(1.0)


def test_dataset_signer_split_has_zero_leakage() -> None:
    samples = generate_synthetic_isl_dataset(recordings_per_class=12, num_signers=6, seq_len=12)
    splits = split_by_signer(samples, train_ratio=0.65, val_ratio=0.15, seed=7)
    assert_no_split_leakage(splits)
    train_signers = {s.signer_id for s in splits.train}
    val_signers = {s.signer_id for s in splits.val}
    test_signers = {s.signer_id for s in splits.test}
    assert train_signers.isdisjoint(val_signers)
    assert train_signers.isdisjoint(test_signers)
    assert val_signers.isdisjoint(test_signers)


def test_dataset_rejects_duplicate_sample_ids() -> None:
    vec = np.zeros((128,), dtype=np.float32)
    seq = np.zeros((8, 128), dtype=np.float32)
    s1 = ISLSample("dup_1", "s1", "ALPHABET", "A", vec, seq)
    s2 = ISLSample("dup_1", "s2", "ALPHABET", "B", vec, seq)
    with pytest.raises(DatasetValidationError):
        validate_samples([s1, s2])


def test_expert_selector_invokes_only_selected_expert() -> None:
    experts: dict[str, LoadedExpert] = {}
    spies: dict[str, MagicMock] = {}
    for cat in CATEGORIES:
        classes = CATEGORY_CLASSES[cat]
        mock_model = MagicMock()
        mock_model.classes_ = np.array(list(classes))
        probs = np.full((1, len(classes)), 0.01, dtype=np.float64)
        probs[0, 0] = 1.0 - 0.01 * (len(classes) - 1)
        mock_model.predict_proba.return_value = probs
        spies[cat] = mock_model
        experts[cat] = LoadedExpert(
            category=cat,
            model=mock_model,
            classes=classes,
            threshold=0.5,
            is_sequence=cat in ("WORD", "PHRASE"),
        )

    selector = ExpertSelector(experts)
    routing = RoutingResult(accepted=True, category="NUMBER", confidence=0.91)
    pred = selector.select_and_predict(
        routing,
        static_features=np.zeros((128,), dtype=np.float32),
        sequence_features=np.zeros((24, 128), dtype=np.float32),
    )

    assert pred.accepted is True
    assert pred.category == "NUMBER"
    assert pred.label == "0"
    assert spies["NUMBER"].predict_proba.call_count == 1
    for other in ("ALPHABET", "WORD", "PHRASE"):
        assert spies[other].predict_proba.call_count == 0


def test_expert_selector_invokes_none_when_router_rejects() -> None:
    mock_expert = MagicMock()
    selector = ExpertSelector(
        {
            "ALPHABET": LoadedExpert(
                category="ALPHABET",
                model=mock_expert,
                classes=CATEGORY_CLASSES["ALPHABET"],
                threshold=0.5,
                is_sequence=False,
            )
        }
    )
    rejected_routing = RoutingResult(
        accepted=False, category=None, confidence=0.41, reason="low_confidence"
    )
    pred = selector.select_and_predict(
        rejected_routing,
        static_features=np.zeros((128,), dtype=np.float32),
    )
    assert pred.accepted is False
    assert pred.reason == "low_confidence"
    assert mock_expert.predict_proba.call_count == 0


def test_cuda_models_forward_and_adapter_shapes() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mlp = StaticMLPNet(input_dim=128, num_classes=26, hidden_dim=64)
    mlp_adapter = TorchClassifierAdapter(mlp, classes=CATEGORY_CLASSES["ALPHABET"], device=device)
    static_probs = mlp_adapter.predict_proba(np.zeros((1, 128), dtype=np.float32))
    assert static_probs.shape == (1, 26)
    assert np.isclose(np.sum(static_probs), 1.0, atol=1e-4)

    lstm = TemporalLSTMNet(input_dim=128, num_classes=15, hidden_dim=32, num_layers=2)
    lstm_adapter = TorchClassifierAdapter(lstm, classes=CATEGORY_CLASSES["WORD"], device=device)
    seq_probs = lstm_adapter.predict_proba(np.zeros((1, 24, 128), dtype=np.float32))
    assert seq_probs.shape == (1, 15)
    assert np.isclose(np.sum(seq_probs), 1.0, atol=1e-4)


def test_numpy_mlp_adapter_matches_torch_and_is_thread_safe() -> None:
    net = StaticMLPNet(input_dim=128, num_classes=4, hidden_dim=32)
    x = np.random.default_rng(0).normal(0.0, 0.3, size=(1, 128)).astype(np.float32)
    torch_probs = TorchClassifierAdapter(net, classes=CATEGORIES, device="cpu").predict_proba(x)
    numpy_probs = NumpyMLPAdapter(net, classes=CATEGORIES).predict_proba(x)
    assert np.allclose(torch_probs, numpy_probs, atol=1e-5)


def test_sentence_builder_combines_letters_words_and_resets() -> None:
    sb = SentenceBuilder()
    sb.add_prediction("ALPHABET", "H")
    sb.add_prediction("ALPHABET", "H")  # consecutive duplicate ignored
    sb.add_prediction("ALPHABET", "I")
    sb.add_prediction("WORD", "Hello")
    sb.add_prediction("PHRASE", "How are you?")
    assert sb.text == "HI Hello How are you?"
    sb.reset()
    assert sb.text == ""


def test_save_and_load_dataset_npz_roundtrip(tmp_path: Path) -> None:
    samples = generate_synthetic_isl_dataset(recordings_per_class=2, num_signers=3, seq_len=8)
    npz_file = save_dataset_npz(samples, tmp_path / "roundtrip.npz")
    loaded = load_dataset_npz(npz_file)
    assert len(loaded) == len(samples)
    assert loaded[0].sample_id == samples[0].sample_id
    assert np.allclose(loaded[0].static_features, samples[0].static_features)


def test_extract_dataset_from_directory_handles_images_videos_and_missing_hands(
    tmp_path: Path,
) -> None:
    (tmp_path / "ALPHABET" / "A").mkdir(parents=True)
    (tmp_path / "WORD" / "Hello").mkdir(parents=True)
    (tmp_path / "ALPHABET" / "A" / "signer01__01.jpg").write_bytes(b"img")
    (tmp_path / "ALPHABET" / "A" / "signer02__02.jpg").write_bytes(b"img-no-hand")
    (tmp_path / "WORD" / "Hello" / "signer01__01.mp4").write_bytes(b"vid")

    class StubDetector:
        def detect(self, rgb_frame: np.ndarray) -> np.ndarray | None:
            if float(rgb_frame[0, 0, 0]) == 0.0:
                return None
            return np.linspace(0.1, 0.9, num=63, dtype=np.float32).reshape(21, 3)

    def fake_img(path: Path) -> np.ndarray:
        val = 0 if "02" in path.name else 1
        return np.full((8, 8, 3), val, dtype=np.uint8)

    def fake_vid(_path: Path) -> list[np.ndarray]:
        return [np.ones((8, 8, 3), dtype=np.uint8) for _ in range(4)]

    samples, skipped = extract_dataset_from_directory(
        tmp_path,
        detector=StubDetector(),
        target_seq_len=12,
        image_reader=fake_img,
        video_reader=fake_vid,
    )
    assert len(samples) == 2
    assert len(skipped) == 1
    assert samples[0].signer_id == "signer01"
    assert samples[1].sequence_features.shape == (12, 128)


def test_calibrate_confidence_threshold_and_confusion_report() -> None:
    probs = np.array(
        [
            [0.92, 0.08],
            [0.85, 0.15],
            [0.52, 0.48],  # wrong if predicted A, below 0.60
            [0.10, 0.90],
        ],
        dtype=np.float64,
    )
    y_true = ["ALPHABET", "ALPHABET", "NUMBER", "NUMBER"]
    cal = calibrate_confidence_threshold(probs, y_true, classes=["ALPHABET", "NUMBER"])
    assert cal.threshold >= 0.55
    assert cal.accepted_precision == 1.0
    assert cal.coverage == pytest.approx(0.75)

    report = compute_classification_report(
        ["ALPHABET", "NUMBER"], ["ALPHABET", "ALPHABET"], labels=["ALPHABET", "NUMBER"]
    )
    assert report["confusion_matrix"] == [[1, 0], [1, 0]]
    assert report["per_class"]["ALPHABET"]["precision"] == pytest.approx(0.5)
