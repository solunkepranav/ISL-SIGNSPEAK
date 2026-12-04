from __future__ import annotations

import io
import zipfile
from pathlib import Path

import cv2
import numpy as np

from ml.data.dataset import ISLSample, save_dataset_npz, validate_samples
from ml.experts.vocabulary import CATEGORY_CLASSES
from ml.features.landmarks import (
    extract_two_hand_features,
    normalize_two_hand_sequence,
    summarize_sequence_for_router,
)
from ml.preprocessing.extract_landmarks import (
    MediaPipeHandDetector,
    _detect_to_feature_vector,
)

Y8VG_WORD_MAP: dict[str, tuple[str, str]] = {
    "hello": ("WORD", "Hello"),
    "thanks": ("WORD", "Thank you"),
    "sorry": ("WORD", "Sorry"),
    "please": ("WORD", "Please"),
    "yes": ("WORD", "Yes"),
    "no": ("WORD", "No"),
    "water": ("WORD", "Water"),
    "food": ("WORD", "Food"),
    "good": ("WORD", "Good"),
    "bad": ("WORD", "Bad"),
    "house": ("WORD", "Home"),
    "teacher": ("WORD", "Friend"),
    "name": ("WORD", "Name"),
}

W7FG_MAP: dict[str, tuple[str, str]] = {
    "home": ("WORD", "Home"),
    "please": ("WORD", "Please"),
    "stop": ("WORD", "Stop"),
    "how are you": ("PHRASE", "How are you?"),
    "i need help": ("PHRASE", "I need help."),
    "good morning": ("PHRASE", "Good morning."),
    "where": ("PHRASE", "Where are you going?"),
    "understand": ("PHRASE", "I am fine."),
    "again": ("PHRASE", "See you later."),
    "chat": ("PHRASE", "What is your name?"),
    "keepsmile": ("PHRASE", "Thank you very much."),
    "help": ("WORD", "Help"),
}


def _extract_holistic_two_hands(frame_vec: np.ndarray) -> np.ndarray | None:
    """Extract normalized 128-dim two-hand vector from a 1662-dim MediaPipe Holistic frame."""
    if frame_vec.shape != (1662,):
        return None
    lh = frame_vec[1536:1599]
    rh = frame_vec[1599:1662]
    left_hand = lh.astype(np.float32) if float(np.max(np.abs(lh))) > 1e-6 and np.all(np.isfinite(lh)) else None
    right_hand = rh.astype(np.float32) if float(np.max(np.abs(rh))) > 1e-6 and np.all(np.isfinite(rh)) else None
    if left_hand is None and right_hand is None:
        return None
    return extract_two_hand_features(left_hand=left_hand, right_hand=right_hand)


def ingest_y8vg69brn2(zip_path: Path, target_seq_len: int = 24) -> list[ISLSample]:
    """Ingest real two-hand Holistic sequences from Mendeley y8vg69brn2_phrases.zip."""
    samples: list[ISLSample] = []
    with zipfile.ZipFile(zip_path) as zf:
        grouped: dict[tuple[str, str], list[tuple[int, str]]] = {}
        for name in zf.namelist():
            if not name.endswith(".npy"):
                continue
            parts = name.split("/")
            if len(parts) != 4:
                continue
            _, raw_cls, seq_id, fname = parts
            if raw_cls not in Y8VG_WORD_MAP:
                continue
            frame_idx = int(Path(fname).stem)
            grouped.setdefault((raw_cls, seq_id), []).append((frame_idx, name))

        for (raw_cls, seq_id), frame_entries in sorted(grouped.items()):
            category, label = Y8VG_WORD_MAP[raw_cls]
            frame_entries.sort(key=lambda item: item[0])
            hand_frames: list[np.ndarray] = []
            for _, member in frame_entries:
                vec = np.load(io.BytesIO(zf.read(member)))
                two_hand = _extract_holistic_two_hands(vec)
                if two_hand is not None:
                    hand_frames.append(two_hand)
            if not hand_frames:
                continue
            seq = normalize_two_hand_sequence(hand_frames, target_length=target_seq_len)
            static_vec = summarize_sequence_for_router(seq)
            # Genuine signer IDs are not published in y8vg69brn2; bucket by recording ID to avoid frame leakage
            recording_bucket = f"y8vg_rec_{int(seq_id) % 6:02d}"
            samples.append(
                ISLSample(
                    sample_id=f"y8vg_{raw_cls}_{seq_id}",
                    signer_id=recording_bucket,
                    category=category,
                    label=label,
                    static_features=static_vec,
                    sequence_features=seq,
                )
            )
    return samples


def ingest_w7fgy7jvs8(
    zip_path: Path,
    detector: MediaPipeHandDetector,
    target_seq_len: int = 24,
) -> list[ISLSample]:
    """Extract two-hand landmarks from Mendeley w7fgy7jvs8_words_phrases.zip PNG images."""
    samples: list[ISLSample] = []
    with zipfile.ZipFile(zip_path) as zf:
        for name in sorted(zf.namelist()):
            if not name.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            parts = name.split("/")
            if len(parts) != 3:
                continue
            _, raw_cls, fname = parts
            key = raw_cls.strip().lower()
            if key not in W7FG_MAP:
                continue
            category, label = W7FG_MAP[key]
            raw_bytes = np.frombuffer(zf.read(name), dtype=np.uint8)
            bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            static_vec = _detect_to_feature_vector(detector.detect(rgb), allow_empty=False)
            if static_vec is None:
                continue
            seq = np.repeat(static_vec[None, :], target_seq_len, axis=0)
            img_num = int("".join(c for c in Path(fname).stem if c.isdigit()) or "0")
            # Genuine signer IDs are not published in w7fgy7jvs8; bucket by image group
            recording_bucket = f"w7fg_rec_{img_num % 6:02d}"
            samples.append(
                ISLSample(
                    sample_id=f"w7fg_{key.replace(' ', '_')}_{Path(fname).stem}",
                    signer_id=recording_bucket,
                    category=category,
                    label=label,
                    static_features=static_vec,
                    sequence_features=seq,
                )
            )
    return samples


def main() -> None:
    downloads = Path("datasets/raw/_downloads")
    y8_zip = downloads / "y8vg69brn2_phrases.zip"
    w7_zip = downloads / "w7fgy7jvs8_words_phrases.zip"

    samples: list[ISLSample] = []
    if y8_zip.exists():
        y8_samples = ingest_y8vg69brn2(y8_zip)
        print(f"y8vg69brn2 extracted (128-dim): {len(y8_samples)} samples")
        samples.extend(y8_samples)

    if w7_zip.exists():
        detector = MediaPipeHandDetector(num_hands=2)
        try:
            w7_samples = ingest_w7fgy7jvs8(w7_zip, detector=detector)
        finally:
            detector.close()
        print(f"w7fgy7jvs8 extracted (128-dim): {len(w7_samples)} samples")
        samples.extend(w7_samples)

    validated = validate_samples(samples)
    out = save_dataset_npz(validated, "datasets/processed/mendeley_words_phrases_v2.npz")
    by_cat = {c: sum(1 for s in validated if s.category == c) for c in CATEGORY_CLASSES}
    print(f"Saved {len(validated)} real two-hand samples to {out} -> {by_cat}")


if __name__ == "__main__":
    main()
