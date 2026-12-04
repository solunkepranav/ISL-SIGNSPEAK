from __future__ import annotations

import csv
import io
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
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
from ml.experts.vocabulary import ALPHABET_CLASSES, CATEGORY_CLASSES, NUMBER_CLASSES
from ml.preprocessing.extract_landmarks import (
    MediaPipeHandDetector,
    _detect_to_feature_vector,
)

HF_BASE = "https://huggingface.co/datasets/kirandevraj/ISL-Fingerspelling/resolve/main"


def download_and_extract_hf_fingerspelling(
    cache_dir: str | Path = "datasets/raw/isl_fingerspelling",
    max_per_letter: int = 80,
    target_seq_len: int = 24,
) -> list[ISLSample]:
    """Extract two-hand (128-dim) landmarks from kirandevraj/ISL-Fingerspelling clips."""
    root = Path(cache_dir)
    videos_dir = root / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)

    letter_csv_path = root / "letter_annotations.csv"
    signer_csv_path = root / "signer_split.csv"

    if not letter_csv_path.exists():
        letter_csv_path.write_text(
            httpx.get(f"{HF_BASE}/letter_annotations.csv", follow_redirects=True, timeout=30).text,
            encoding="utf-8",
        )
    if not signer_csv_path.exists():
        signer_csv_path.write_text(
            httpx.get(f"{HF_BASE}/signer_split.csv", follow_redirects=True, timeout=30).text,
            encoding="utf-8",
        )

    signer_map = {
        r["uid"]: r["signer"]
        for r in csv.DictReader(io.StringIO(signer_csv_path.read_text(encoding="utf-8")))
    }

    by_char: dict[str, list[tuple[str, str, int, int, int]]] = defaultdict(list)
    for r in csv.DictReader(io.StringIO(letter_csv_path.read_text(encoding="utf-8"))):
        ch = r["letter"].strip().upper()
        if ch in ALPHABET_CLASSES or ch in NUMBER_CLASSES:
            uid = r["uid"]
            signer = signer_map.get(uid, "hf_unknown")
            by_char[ch].append(
                (uid, signer, int(r["char_index"]), int(r["start_frame"]), int(r["end_frame"]))
            )

    selected_items: list[tuple[str, str, str, int, int, int]] = []
    selected_uids: set[str] = set()
    for ch in sorted(by_char):
        items = by_char[ch]
        per_signer: Counter[str] = Counter()
        count = 0
        for uid, signer, cidx, sf, ef in items:
            if per_signer[signer] < max(8, max_per_letter // 3):
                selected_items.append((ch, uid, signer, cidx, sf, ef))
                selected_uids.add(uid)
                per_signer[signer] += 1
                count += 1
                if count >= max_per_letter:
                    break

    def _download_video(uid: str) -> None:
        dest = videos_dir / f"{uid}.mp4"
        if dest.exists() and dest.stat().st_size > 10_000:
            return
        url = f"{HF_BASE}/videos/{uid}.mp4"
        resp = httpx.get(url, follow_redirects=True, timeout=60)
        resp.raise_for_status()
        dest.write_bytes(resp.content)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_download_video, sorted(selected_uids)))

    ann_by_uid: dict[str, list[tuple[str, str, int, int, int]]] = defaultdict(list)
    for ch, uid, signer, cidx, sf, ef in selected_items:
        ann_by_uid[uid].append((ch, signer, cidx, sf, ef))

    detector = MediaPipeHandDetector(min_detection_confidence=0.4, num_hands=2)
    samples: list[ISLSample] = []
    try:
        for uid, entries in sorted(ann_by_uid.items()):
            cap = cv2.VideoCapture(str(videos_dir / f"{uid}.mp4"))
            if not cap.isOpened():
                continue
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

            for ch, signer, cidx, sf, ef in entries:
                lo = max(0, min(sf, len(frames) - 1))
                hi = max(lo + 1, min(ef + 1, len(frames)))
                mid = (lo + hi) // 2
                probe_indices = [mid] + [i for i in range(lo, hi) if i != mid][:4]
                static_vec = None
                for idx in probe_indices:
                    static_vec = _detect_to_feature_vector(
                        detector.detect(frames[idx]), allow_empty=False
                    )
                    if static_vec is not None:
                        break
                if static_vec is None:
                    continue
                seq = np.repeat(static_vec[None, :], target_seq_len, axis=0)
                category = "ALPHABET" if ch in ALPHABET_CLASSES else "NUMBER"
                samples.append(
                    ISLSample(
                        sample_id=f"hf_{uid}_{cidx}_{ch}",
                        signer_id=signer,
                        category=category,
                        label=ch,
                        static_features=static_vec,
                        sequence_features=seq,
                    )
                )
    finally:
        detector.close()

    return samples


def main() -> None:
    hf_samples = download_and_extract_hf_fingerspelling()
    print(f"HF extracted samples (128-dim): {len(hf_samples)}")

    combined: list[ISLSample] = list(hf_samples)
    mendeley_path = Path("datasets/processed/mendeley_words_phrases_v2.npz")
    if mendeley_path.exists():
        combined.extend(load_dataset_npz(mendeley_path))

    validated = validate_samples(combined)
    out = save_dataset_npz(validated, "datasets/processed/real_isl_landmarks_v2_existing.npz")
    by_cat = {c: sum(1 for s in validated if s.category == c) for c in CATEGORY_CLASSES}
    print(f"Saved {len(validated)} two-hand samples to {out} -> {by_cat}")


if __name__ == "__main__":
    main()
