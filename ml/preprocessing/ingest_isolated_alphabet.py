from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np

from ml.data.dataset import (
    ISLSample,
    load_dataset_npz,
    save_dataset_npz,
    validate_samples,
)
from ml.experts.vocabulary import ALPHABET_CLASSES, CATEGORY_CLASSES
from ml.preprocessing.extract_landmarks import (
    MediaPipeHandDetector,
    _detect_to_feature_vector,
)

UPSTREAM_REPO = "https://github.com/RealSign62/RealSign-Indian-Sign-Language-Dataset"
UPSTREAM_LICENSE = "CC0-1.0"


def ingest_realsign_alphabet(
    zip_path: str | Path = "datasets/raw/_downloads/realsign_isl_alphabet.zip",
    raw_alphabet_dir: str | Path = "datasets/raw/ALPHABET",
    max_per_split_per_class: dict[str, int] | None = None,
    target_seq_len: int = 24,
) -> tuple[list[ISLSample], dict[str, str], dict[str, int]]:
    """
    Validate, deduplicate (SHA-256), materialize under `datasets/raw/ALPHABET/<A..Z>/`,
    and extract 128-dim two-hand landmarks from RealSign62 Dataset.zip.
    """
    zpath = Path(zip_path)
    if not zpath.exists():
        raise FileNotFoundError(f"RealSign62 archive not found: {zpath}")

    limits = max_per_split_per_class or {
        "Training": 120,
        "Validation": 30,
        "Testing": 50,
    }
    split_name_map = {
        "Training": "train",
        "Validation": "val",
        "Testing": "test",
    }

    raw_root = Path(raw_alphabet_dir)
    for letter in ALPHABET_CLASSES:
        (raw_root / letter).mkdir(parents=True, exist_ok=True)

    seen_hashes: set[str] = set()
    stats: dict[str, int] = {
        "duplicates_skipped": 0,
        "corrupt_or_low_quality_skipped": 0,
        "no_hand_skipped": 0,
        "extracted": 0,
    }
    samples: list[ISLSample] = []
    split_overrides: dict[str, str] = {}

    detector = MediaPipeHandDetector(min_detection_confidence=0.35, num_hands=2)
    try:
        with zipfile.ZipFile(zpath) as zf:
            all_names = zf.namelist()
            for upstream_split, target_split in split_name_map.items():
                limit = limits[upstream_split]
                for letter in ALPHABET_CLASSES:
                    prefix = f"{upstream_split}/{letter}/"
                    candidates = sorted(
                        n
                        for n in all_names
                        if n.startswith(prefix) and n.lower().endswith((".jpg", ".jpeg", ".png"))
                    )
                    kept = 0
                    for member in candidates:
                        if kept >= limit:
                            break
                        raw_bytes = zf.read(member)
                        digest = hashlib.sha256(raw_bytes).hexdigest()
                        if digest in seen_hashes:
                            stats["duplicates_skipped"] += 1
                            continue
                        seen_hashes.add(digest)

                        bgr = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                        if bgr is None or bgr.shape[0] < 64 or bgr.shape[1] < 64:
                            stats["corrupt_or_low_quality_skipped"] += 1
                            continue

                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        vec = _detect_to_feature_vector(detector.detect(rgb), allow_empty=False)
                        if vec is None:
                            stats["no_hand_skipped"] += 1
                            continue

                        stem = Path(member).stem
                        out_img = raw_root / letter / f"{target_split}__{stem}.jpg"
                        if not out_img.exists():
                            out_img.write_bytes(raw_bytes)

                        sample_id = f"realsign_{target_split}_{letter}_{stem}"
                        seq = np.repeat(vec[None, :], target_seq_len, axis=0)
                        samples.append(
                            ISLSample(
                                sample_id=sample_id,
                                signer_id="unavailable",
                                category="ALPHABET",
                                label=letter,
                                static_features=vec,
                                sequence_features=seq,
                            )
                        )
                        split_overrides[sample_id] = target_split
                        kept += 1
                        stats["extracted"] += 1
    finally:
        detector.close()

    metadata = {
        "source": UPSTREAM_REPO,
        "license": UPSTREAM_LICENSE,
        "sign_language": "Indian Sign Language (ISL) — two-handed and one-handed alphabet",
        "is_isolated_alphabet": True,
        "signer_metadata_available": False,
        "signer_note": "Upstream README reports 4 contributors; per-image signer_id is unavailable.",
        "split_strategy": "Preserves upstream Training/Validation/Testing split directories.",
        "stats": stats,
    }
    (raw_root / "SOURCE_METADATA.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return validate_samples(samples), split_overrides, stats


def main() -> None:
    samples, split_overrides, stats = ingest_realsign_alphabet()
    print("RealSign62 stats:", stats)

    alpha_out = save_dataset_npz(samples, "datasets/processed/realsign_alphabet_v2.npz")
    Path("datasets/processed/realsign_alphabet_v2.splits.json").write_text(
        json.dumps(split_overrides, indent=2), encoding="utf-8"
    )
    print(f"Saved {len(samples)} isolated alphabet samples to {alpha_out}")

    # Merge isolated RealSign62 ALPHABET with existing NUMBER, WORD, PHRASE from real_isl_landmarks_v2_existing.npz
    existing_path = Path("datasets/processed/real_isl_landmarks_v2_existing.npz")
    combined: list[ISLSample] = list(samples)
    if existing_path.exists():
        existing = load_dataset_npz(existing_path)
        for s in existing:
            if s.category != "ALPHABET":
                combined.append(s)

    validated = validate_samples(combined)
    combined_out = save_dataset_npz(validated, "datasets/processed/real_isl_landmarks_v2.npz")
    Path("datasets/processed/real_isl_landmarks_v2.splits.json").write_text(
        json.dumps(split_overrides, indent=2), encoding="utf-8"
    )
    by_cat = {c: sum(1 for s in validated if s.category == c) for c in CATEGORY_CLASSES}
    print(f"Combined v2 dataset saved to {combined_out}: {len(validated)} samples -> {by_cat}")


if __name__ == "__main__":
    main()
