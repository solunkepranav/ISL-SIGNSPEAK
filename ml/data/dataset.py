from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ml.experts.vocabulary import ALL_CLASSES, CATEGORY_CLASSES
from ml.features.landmarks import (
    FEATURE_SCHEMA_VERSION,
    SINGLE_HAND_DIM,
    STATIC_FEATURE_DIM,
    TOTAL_FEATURE_DIM,
    TWO_HAND_COORD_DIM,
    extract_two_hand_features,
    normalize_two_hand_sequence,
    summarize_sequence_for_router,
)
from ml.router.router import CATEGORIES


class DatasetValidationError(ValueError):
    """Raised when dataset samples or signer-independent splits violate invariants."""


@dataclass(frozen=True)
class ISLSample:
    sample_id: str
    signer_id: str
    category: str
    label: str
    static_features: np.ndarray  # shape (63,)
    sequence_features: np.ndarray  # shape (T, 63)


@dataclass(frozen=True)
class SplitDataset:
    train: list[ISLSample]
    val: list[ISLSample]
    test: list[ISLSample]


def validate_samples(samples: Iterable[ISLSample]) -> list[ISLSample]:
    """Validate sample labels, finiteness, bounds, and duplicate recording IDs."""
    validated: list[ISLSample] = []
    seen_ids: set[str] = set()
    valid_all = set(ALL_CLASSES)

    for sample in samples:
        if not sample.sample_id or not sample.signer_id:
            raise DatasetValidationError("sample_id and signer_id must be non-empty.")
        if sample.sample_id in seen_ids:
            raise DatasetValidationError(f"Duplicate sample_id detected: {sample.sample_id!r}.")
        seen_ids.add(sample.sample_id)

        if sample.category not in CATEGORIES:
            raise DatasetValidationError(f"Invalid category {sample.category!r}.")
        if sample.label not in valid_all or sample.label not in CATEGORY_CLASSES[sample.category]:
            raise DatasetValidationError(
                f"Label {sample.label!r} does not belong to category {sample.category!r}."
            )

        static_arr = np.asarray(sample.static_features, dtype=np.float32)
        seq_arr = np.asarray(sample.sequence_features, dtype=np.float32)
        if static_arr.shape != (TOTAL_FEATURE_DIM,):
            raise DatasetValidationError(
                f"Sample {sample.sample_id}: static_features must have shape ({TOTAL_FEATURE_DIM},), got {static_arr.shape}."
            )
        if seq_arr.ndim != 2 or seq_arr.shape[1] != TOTAL_FEATURE_DIM or seq_arr.shape[0] == 0:
            raise DatasetValidationError(
                f"Sample {sample.sample_id}: sequence_features must have shape (T, {TOTAL_FEATURE_DIM}), got {seq_arr.shape}."
            )
        if not np.all(np.isfinite(static_arr)) or not np.all(np.isfinite(seq_arr)):
            raise DatasetValidationError(f"Sample {sample.sample_id}: contains NaN or Inf.")
        if float(np.min(static_arr)) < -1.0 or float(np.max(static_arr)) > 1.0:
            raise DatasetValidationError(f"Sample {sample.sample_id}: static_features out of [-1, 1].")
        validated.append(sample)

    if not validated:
        raise DatasetValidationError("Dataset cannot be empty.")
    return validated


def split_by_signer(
    samples: list[ISLSample],
    train_ratio: float = 0.65,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> SplitDataset:
    """
    Create deterministic signer-independent train/val/test splits with zero leakage.

    Signers are stratified by the set of categories they perform so multi-source
    datasets (e.g., separate Alphabet vs. Word signers) distribute every category
    across train, validation, and test splits without sharing any signer_id.
    """
    validated = validate_samples(samples)
    signer_cats: dict[str, set[str]] = {}
    for s in validated:
        signer_cats.setdefault(s.signer_id, set()).add(s.category)

    if len(signer_cats) < 3:
        raise DatasetValidationError("Need at least 3 distinct signers for train/val/test split.")

    groups: dict[tuple[str, ...], list[str]] = {}
    for sid, cats in sorted(signer_cats.items()):
        groups.setdefault(tuple(sorted(cats)), []).append(sid)

    rng = np.random.default_rng(seed)
    train_signers: set[str] = set()
    val_signers: set[str] = set()
    test_signers: set[str] = set()

    for _sig, sids in sorted(groups.items()):
        shuffled = list(sids)
        rng.shuffle(shuffled)
        n_total = len(shuffled)
        if n_total >= 3:
            n_train = max(1, round(n_total * train_ratio))
            n_val = max(1, round(n_total * val_ratio))
            if n_train + n_val >= n_total:
                n_train = max(1, n_total - 2)
                n_val = 1
            train_signers.update(shuffled[:n_train])
            val_signers.update(shuffled[n_train : n_train + n_val])
            test_signers.update(shuffled[n_train + n_val :])
        elif n_total == 2:
            train_signers.add(shuffled[0])
            test_signers.add(shuffled[1])
        else:
            train_signers.add(shuffled[0])

    train = [s for s in validated if s.signer_id in train_signers]
    val = [s for s in validated if s.signer_id in val_signers]
    test = [s for s in validated if s.signer_id in test_signers]

    assert_no_split_leakage(SplitDataset(train=train, val=val, test=test))
    return SplitDataset(train=train, val=val, test=test)


def assert_no_split_leakage(splits: SplitDataset) -> None:
    """Verify zero signer or sample_id overlap across train, validation, and test splits."""
    sets = [
        ("train", splits.train),
        ("val", splits.val),
        ("test", splits.test),
    ]
    for name, items in sets:
        if not items:
            raise DatasetValidationError(f"Split '{name}' is empty.")

    signer_sets = {
        name: {s.signer_id for s in items if s.signer_id != "unavailable"}
        for name, items in sets
    }
    id_sets = {name: {s.sample_id for s in items} for name, items in sets}

    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap_signers = signer_sets[a] & signer_sets[b]
        if overlap_signers:
            raise DatasetValidationError(
                f"Signer leakage between {a} and {b}: {sorted(overlap_signers)}"
            )
        overlap_ids = id_sets[a] & id_sets[b]
        if overlap_ids:
            raise DatasetValidationError(
                f"Sample ID leakage between {a} and {b}: {sorted(overlap_ids)}"
            )


def generate_synthetic_isl_dataset(
    recordings_per_class: int = 36,
    num_signers: int = 12,
    seq_len: int = 24,
    seed: int = 42,
) -> list[ISLSample]:
    """
    Generate a structured synthetic MediaPipe landmark dataset covering all 61 ISL classes.

    Each category occupies a distinct geometric/kinematic regime (static hand shapes for
    ALPHABET/NUMBER vs. smooth temporal trajectories for WORD/PHRASE) with per-signer
    biomechanical bias and frame jitter so signer-independent generalization is non-trivial.
    """
    rng = np.random.default_rng(seed)
    signer_ids = [f"signer_{i:02d}" for i in range(num_signers)]
    # Signer-specific geometric scale & rotational bias
    signer_biases = {
        sid: rng.normal(0.0, 0.045, size=(TWO_HAND_COORD_DIM,)).astype(np.float32)
        for sid in signer_ids
    }

    # Category-level structural prototypes to give each MoE branch coherent geometry
    category_anchors = {
        cat: rng.normal(0.0, 0.55, size=(TWO_HAND_COORD_DIM,)).astype(np.float32)
        for cat in CATEGORIES
    }

    samples: list[ISLSample] = []
    t_axis = np.linspace(0.0, 1.0, num=seq_len, dtype=np.float32)[:, None]

    for cat in CATEGORIES:
        cat_anchor = category_anchors[cat]
        is_dynamic = cat in ("WORD", "PHRASE")
        for cls_idx, label in enumerate(CATEGORY_CLASSES[cat]):
            class_offset = rng.normal(0.0, 0.35, size=(TWO_HAND_COORD_DIM,)).astype(np.float32)
            motion_freq = float(rng.uniform(1.0, 3.5))
            motion_dir = rng.normal(0.0, 0.25, size=(TWO_HAND_COORD_DIM,)).astype(np.float32)
            use_two_hands = is_dynamic or (cls_idx % 2 == 0)

            for rec_idx in range(recordings_per_class):
                signer_id = signer_ids[rec_idx % num_signers]
                signer_bias = signer_biases[signer_id]
                base_pose = cat_anchor + class_offset + signer_bias

                if is_dynamic:
                    phase = float(rng.uniform(-0.2, 0.2))
                    wave = np.sin(2.0 * np.pi * motion_freq * t_axis + phase)
                    seq_raw = base_pose[None, :] + wave * motion_dir[None, :]
                    seq_raw += rng.normal(0.0, 0.035, size=(seq_len, TWO_HAND_COORD_DIM)).astype(
                        np.float32
                    )
                else:
                    drift = rng.normal(0.0, 0.015, size=(seq_len, TWO_HAND_COORD_DIM)).astype(
                        np.float32
                    )
                    seq_raw = base_pose[None, :] + drift

                frame_vecs: list[np.ndarray] = []
                for frame_coords in seq_raw:
                    left_raw = frame_coords[0:SINGLE_HAND_DIM] if use_two_hands else None
                    right_raw = frame_coords[SINGLE_HAND_DIM:TWO_HAND_COORD_DIM]
                    frame_vecs.append(
                        extract_two_hand_features(left_hand=left_raw, right_hand=right_raw)
                    )

                norm_seq = normalize_two_hand_sequence(
                    np.stack(frame_vecs, axis=0), target_length=seq_len
                )
                static_vec = (
                    summarize_sequence_for_router(norm_seq)
                    if is_dynamic
                    else norm_seq[seq_len // 2]
                )

                safe_label = "".join(ch if ch.isalnum() else "_" for ch in label)
                sample_id = f"{cat}_{safe_label}_{rec_idx:03d}"
                samples.append(
                    ISLSample(
                        sample_id=sample_id,
                        signer_id=signer_id,
                        category=cat,
                        label=label,
                        static_features=static_vec,
                        sequence_features=norm_seq,
                    )
                )

    return validate_samples(samples)


def save_dataset_npz(samples: list[ISLSample], output_path: str | Path) -> Path:
    """Persist validated ISL samples to compressed .npz format."""
    validated = validate_samples(samples)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        schema_version=np.array(FEATURE_SCHEMA_VERSION),
        feature_dim=np.array(STATIC_FEATURE_DIM),
        sample_id=np.array([s.sample_id for s in validated]),
        signer_id=np.array([s.signer_id for s in validated]),
        category=np.array([s.category for s in validated]),
        label=np.array([s.label for s in validated]),
        static_features=np.stack([s.static_features for s in validated], axis=0),
        sequence_features=np.stack([s.sequence_features for s in validated], axis=0),
    )
    return out


def load_dataset_npz(input_path: str | Path) -> list[ISLSample]:
    """Load and validate ISL samples from a compressed .npz archive."""
    src = Path(input_path)
    if not src.exists() or not src.is_file():
        raise DatasetValidationError(f"Dataset archive not found: {src}")
    with np.load(src, allow_pickle=False) as archive:
        required = {
            "sample_id",
            "signer_id",
            "category",
            "label",
            "static_features",
            "sequence_features",
        }
        missing = required - set(archive.files)
        if missing:
            raise DatasetValidationError(f"Dataset archive missing arrays: {sorted(missing)}")

        sample_ids = archive["sample_id"]
        signer_ids = archive["signer_id"]
        categories = archive["category"]
        labels = archive["label"]
        static_arr = archive["static_features"]
        seq_arr = archive["sequence_features"]

    samples = [
        ISLSample(
            sample_id=str(sample_ids[i]),
            signer_id=str(signer_ids[i]),
            category=str(categories[i]),
            label=str(labels[i]),
            static_features=np.asarray(static_arr[i], dtype=np.float32),
            sequence_features=np.asarray(seq_arr[i], dtype=np.float32),
        )
        for i in range(len(sample_ids))
    ]
    return validate_samples(samples)
