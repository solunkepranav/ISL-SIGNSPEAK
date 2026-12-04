from __future__ import annotations

from pathlib import Path

import cv2
import httpx
import numpy as np

from ml.data.dataset import (
    ISLSample,
    load_dataset_npz,
    save_dataset_npz,
    validate_samples,
)
from ml.experts.vocabulary import CATEGORY_CLASSES
from ml.preprocessing.extract_landmarks import (
    MediaPipeHandDetector,
    _detect_to_feature_vector,
)

ISLRTC_BASE = (
    "https://huggingface.co/datasets/silentone0725/"
    "Indian_Sign_Language_Data.gov_Rencoded/resolve/main"
)

NUMBER_VIDEOS: dict[str, str] = {
    "0": "Z/Zero.mp4",
    "1": "Numbers/1_One.mp4",
    "2": "Numbers/2_Two.mp4",
    "3": "Numbers/3_Three.mp4",
    "4": "Numbers/4_Four.mp4",
    "5": "Numbers/5_Five.mp4",
    "6": "Numbers/6_Six.mp4",
    "7": "Numbers/7_Seven.mp4",
    "8": "Numbers/8_Eight.mp4",
    "9": "Numbers/9_Nine.mp4",
}


def download_and_extract_islrtc_numbers(
    cache_dir: str | Path = "datasets/raw/islrtc_numbers",
    max_frames_per_digit: int = 40,
    target_seq_len: int = 24,
) -> list[ISLSample]:
    """Extract two-hand (128-dim) landmarks from ISLRTC 0-9 videos."""
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)

    detector = MediaPipeHandDetector(min_detection_confidence=0.4, num_hands=2)
    samples: list[ISLSample] = []
    try:
        for digit, rel_path in sorted(NUMBER_VIDEOS.items()):
            dest = root / f"digit_{digit}.mp4"
            if not dest.exists() or dest.stat().st_size < 10_000:
                resp = httpx.get(f"{ISLRTC_BASE}/{rel_path}", follow_redirects=True, timeout=60)
                resp.raise_for_status()
                dest.write_bytes(resp.content)

            cap = cv2.VideoCapture(str(dest))
            frames: list[np.ndarray] = []
            try:
                while True:
                    ok, bgr = cap.read()
                    if not ok:
                        break
                    frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            finally:
                cap.release()

            if not frames:
                continue

            indices = np.linspace(
                0, len(frames) - 1, num=min(len(frames), max_frames_per_digit * 2), dtype=int
            )
            kept = 0
            for idx in indices:
                static_vec = _detect_to_feature_vector(
                    detector.detect(frames[int(idx)]), allow_empty=False
                )
                if static_vec is None:
                    continue
                seq = np.repeat(static_vec[None, :], target_seq_len, axis=0)
                # Genuine signer IDs are unavailable in ISLRTC files; bucket frames by group
                recording_bucket = f"islrtc_rec_{kept % 6:02d}"
                samples.append(
                    ISLSample(
                        sample_id=f"islrtc_num_{digit}_{kept:03d}",
                        signer_id=recording_bucket,
                        category="NUMBER",
                        label=digit,
                        static_features=static_vec,
                        sequence_features=seq,
                    )
                )
                kept += 1
                if kept >= max_frames_per_digit:
                    break
    finally:
        detector.close()

    return samples


def main() -> None:
    num_samples = download_and_extract_islrtc_numbers()
    print(f"ISLRTC number samples extracted (128-dim): {len(num_samples)}")

    real_path = Path("datasets/processed/real_isl_landmarks_v2_existing.npz")
    existing = load_dataset_npz(real_path) if real_path.exists() else []
    merged_map = {s.sample_id: s for s in existing}
    for s in num_samples:
        merged_map[s.sample_id] = s

    validated = validate_samples(list(merged_map.values()))
    out = save_dataset_npz(validated, real_path)
    by_cat = {c: sum(1 for s in validated if s.category == c) for c in CATEGORY_CLASSES}
    print(f"Updated two-hand dataset {out}: {len(validated)} samples -> {by_cat}")


if __name__ == "__main__":
    main()
