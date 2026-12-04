from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import numpy as np

from ml.data.dataset import (
    ISLSample,
    load_dataset_npz,
    save_dataset_npz,
    validate_samples,
)
from ml.experts.vocabulary import CATEGORY_CLASSES
from ml.features.landmarks import (
    FEATURE_SCHEMA_VERSION,
    LANDMARK_COUNT,
    LANDMARK_DIMS,
    TOTAL_FEATURE_DIM,
    extract_two_hand_features,
    normalize_two_hand_sequence,
    summarize_sequence_for_router,
)
from ml.router.router import CATEGORIES

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm"})


@dataclass(frozen=True)
class HandDetectionFrame:
    """Detected hands for a single RGB frame, up to 2 hands with MediaPipe handedness."""

    hands: list[np.ndarray]
    handedness: list[str]
    confidences: list[float]


class HandDetector(Protocol):
    """Protocol for single-frame hand landmark detection returning HandDetectionFrame or None."""

    def detect(self, rgb_frame: np.ndarray) -> HandDetectionFrame | np.ndarray | None: ...


class MediaPipeHandDetector:
    """Lazy MediaPipe HandLandmarker wrapper configured for two-hand detection."""

    def __init__(
        self,
        model_path: str | Path = "artifacts/mediapipe/hand_landmarker.task",
        min_detection_confidence: float = 0.5,
        num_hands: int = 2,
    ) -> None:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision

        task_file = Path(model_path)
        if not task_file.exists():
            raise FileNotFoundError(
                f"MediaPipe hand_landmarker.task model not found at {task_file}."
            )
        options = vision.HandLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(task_file)),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
        )
        self._mp = mp
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def detect(self, rgb_frame: np.ndarray) -> HandDetectionFrame | None:
        contiguous = np.ascontiguousarray(rgb_frame, dtype=np.uint8)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=contiguous)
        result = self._landmarker.detect(mp_image)
        if not result.hand_landmarks:
            return None

        hands: list[np.ndarray] = []
        handedness: list[str] = []
        confidences: list[float] = []

        raw_handedness = getattr(result, "handedness", None) or []
        for idx, lms in enumerate(result.hand_landmarks[:2]):
            if len(lms) != LANDMARK_COUNT:
                continue
            coords = np.array([[pt.x, pt.y, pt.z] for pt in lms], dtype=np.float32)
            if coords.shape != (LANDMARK_COUNT, LANDMARK_DIMS) or not np.all(np.isfinite(coords)):
                continue
            hands.append(coords)
            if idx < len(raw_handedness) and raw_handedness[idx]:
                cat = raw_handedness[idx][0]
                handedness.append(str(getattr(cat, "category_name", "") or getattr(cat, "display_name", "")))
                confidences.append(float(getattr(cat, "score", 1.0)))
            else:
                handedness.append("")
                confidences.append(1.0)

        if not hands:
            return None
        return HandDetectionFrame(hands=hands, handedness=handedness, confidences=confidences)

    def close(self) -> None:
        self._landmarker.close()


def _detect_to_feature_vector(
    detection: HandDetectionFrame | np.ndarray | None,
    *,
    allow_empty: bool = False,
) -> np.ndarray | None:
    if detection is None:
        return np.zeros((TOTAL_FEATURE_DIM,), dtype=np.float32) if allow_empty else None
    if isinstance(detection, HandDetectionFrame):
        return extract_two_hand_features(
            hands=detection.hands,
            handedness=detection.handedness if all(detection.handedness) else None,
            confidences=detection.confidences,
            allow_empty=allow_empty,
        )
    # Backward-compatible test stubs returning single (21, 3) ndarray
    return extract_two_hand_features(hands=[detection], handedness=None, allow_empty=allow_empty)


def _parse_signer_from_stem(stem: str) -> str:
    """Extract signer ID from filename '<signer_id>__<recording>' or 'unavailable'."""
    if "__" in stem:
        signer = stem.split("__", 1)[0].strip()
        if signer:
            return signer
    return "unavailable"


def _read_image_rgb(path: Path) -> np.ndarray:
    import cv2

    bgr = cv2.imread(str(path))
    if bgr is None:
        raise ValueError(f"Unable to read image file: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _read_video_rgb_frames(path: Path, max_frames: int = 60) -> list[np.ndarray]:
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Unable to open video file: {path}")
    frames: list[np.ndarray] = []
    try:
        while len(frames) < max_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    return frames


def extract_dataset_from_directory(
    raw_root: str | Path,
    detector: HandDetector,
    target_seq_len: int = 24,
    image_reader: Callable[[Path], np.ndarray] | None = None,
    video_reader: Callable[[Path], list[np.ndarray]] | None = None,
) -> tuple[list[ISLSample], list[str]]:
    """
    Extract two-hand MediaPipe landmarks (128-dim, schema v2.0) from
    `datasets/raw/<CATEGORY>/<LABEL>/*`.
    """
    root = Path(raw_root)
    if not root.exists():
        raise FileNotFoundError(f"Raw dataset root not found: {root}")

    read_img = image_reader or _read_image_rgb
    read_vid = video_reader or _read_video_rgb_frames

    samples: list[ISLSample] = []
    skipped: list[str] = []

    for cat_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        category = cat_dir.name.upper()
        if category not in CATEGORIES:
            skipped.append(f"Unknown category directory: {cat_dir.name}")
            continue
        valid_labels = set(CATEGORY_CLASSES[category])

        for label_dir in sorted(p for p in cat_dir.iterdir() if p.is_dir()):
            label = label_dir.name
            if label not in valid_labels:
                skipped.append(f"Unknown label '{label}' under {category}")
                continue

            for media_path in sorted(p for p in label_dir.iterdir() if p.is_file()):
                ext = media_path.suffix.lower()
                signer_id = _parse_signer_from_stem(media_path.stem)
                sample_id = f"{category}_{label}_{media_path.stem}"

                if ext in IMAGE_EXTENSIONS:
                    rgb = read_img(media_path)
                    vec = _detect_to_feature_vector(detector.detect(rgb), allow_empty=False)
                    if vec is None:
                        skipped.append(f"No hand detected in image {media_path.name}")
                        continue
                    seq = np.repeat(vec[None, :], target_seq_len, axis=0)
                    samples.append(
                        ISLSample(
                            sample_id=sample_id,
                            signer_id=signer_id,
                            category=category,
                            label=label,
                            static_features=vec,
                            sequence_features=seq,
                        )
                    )
                elif ext in VIDEO_EXTENSIONS:
                    frames = read_vid(media_path)
                    frame_vecs: list[np.ndarray] = []
                    for frame in frames:
                        vec = _detect_to_feature_vector(detector.detect(frame), allow_empty=True)
                        if vec is not None:
                            frame_vecs.append(vec)
                    if not frame_vecs or not any(
                        float(v[126]) > 0.5 or float(v[127]) > 0.5 for v in frame_vecs
                    ):
                        skipped.append(f"No hands detected in video {media_path.name}")
                        continue
                    seq = normalize_two_hand_sequence(frame_vecs, target_length=target_seq_len)
                    static_vec = summarize_sequence_for_router(seq)
                    samples.append(
                        ISLSample(
                            sample_id=sample_id,
                            signer_id=signer_id,
                            category=category,
                            label=label,
                            static_features=static_vec,
                            sequence_features=seq,
                        )
                    )
                else:
                    skipped.append(f"Unsupported extension: {media_path.name}")

    validated = validate_samples(samples)
    return validated, skipped


def record_webcam_samples(
    output_npz: str | Path,
    category: str,
    label: str,
    signer_id: str,
    num_samples: int = 10,
    frames_per_sample: int = 24,
    camera_index: int = 0,
    recording_prefix: str | None = None,
) -> Path:
    """
    Capture two-hand webcam recordings for any category/label, merge with existing `.npz`
    if present, and write accompanying recording metadata JSON.
    """
    import cv2

    cat_upper = category.upper()
    if cat_upper not in CATEGORIES or label not in CATEGORY_CLASSES[cat_upper]:
        raise ValueError(f"Invalid category/label pair: {category!r} / {label!r}")
    if not signer_id.strip():
        raise ValueError("signer_id must be non-empty.")

    detector = MediaPipeHandDetector(num_hands=2)
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        detector.close()
        raise RuntimeError(f"Could not open webcam index {camera_index}.")

    stamp = recording_prefix or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    captured: list[ISLSample] = []
    try:
        for idx in range(num_samples):
            seq_vecs: list[np.ndarray] = []
            while len(seq_vecs) < frames_per_sample:
                ok, bgr = cap.read()
                if not ok:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                vec = _detect_to_feature_vector(detector.detect(rgb), allow_empty=False)
                if vec is not None:
                    seq_vecs.append(vec)
            norm_seq = normalize_two_hand_sequence(seq_vecs, target_length=frames_per_sample)
            static_vec = (
                summarize_sequence_for_router(norm_seq)
                if cat_upper in ("WORD", "PHRASE")
                else norm_seq[frames_per_sample // 2]
            )
            rec_id = f"{stamp}_{idx:03d}"
            captured.append(
                ISLSample(
                    sample_id=f"{cat_upper}_{label}_{signer_id}_{rec_id}",
                    signer_id=signer_id.strip(),
                    category=cat_upper,
                    label=label,
                    static_features=static_vec,
                    sequence_features=norm_seq,
                )
            )
    finally:
        cap.release()
        detector.close()

    out_path = Path(output_npz)
    existing = load_dataset_npz(out_path) if out_path.exists() else []
    merged = {s.sample_id: s for s in existing}
    for s in captured:
        merged[s.sample_id] = s

    saved = save_dataset_npz(list(merged.values()), out_path)
    meta_path = out_path.with_suffix(".metadata.json")
    meta_entries: list[dict[str, object]] = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else []
    )
    meta_entries.append(
        {
            "recorded_at_utc": stamp,
            "category": cat_upper,
            "label": label,
            "signer_id": signer_id.strip(),
            "num_samples": len(captured),
            "frames_per_sample": frames_per_sample,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "feature_dim": TOTAL_FEATURE_DIM,
        }
    )
    meta_path.write_text(json.dumps(meta_entries, indent=2), encoding="utf-8")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="ISL SignSpeak two-hand MediaPipe landmark extractor")
    sub = parser.add_subparsers(dest="command", required=True)

    ext_cmd = sub.add_parser("extract", help="Extract landmarks from datasets/raw directory")
    ext_cmd.add_argument("--raw-dir", default="datasets/raw")
    ext_cmd.add_argument("--output", default="datasets/processed/real_isl_landmarks.npz")
    ext_cmd.add_argument("--seq-len", type=int, default=24)

    rec_cmd = sub.add_parser("record", help="Record webcam landmarks for a sign class")
    rec_cmd.add_argument("--category", required=True, choices=list(CATEGORIES))
    rec_cmd.add_argument("--label", required=True)
    rec_cmd.add_argument("--signer", required=True)
    rec_cmd.add_argument("--samples", type=int, default=30)
    rec_cmd.add_argument("--seq-len", type=int, default=24)
    rec_cmd.add_argument("--output", default="datasets/processed/webcam_isl_landmarks.npz")

    args = parser.parse_args()
    if args.command == "extract":
        detector = MediaPipeHandDetector(num_hands=2)
        try:
            samples, skipped = extract_dataset_from_directory(
                args.raw_dir, detector=detector, target_seq_len=args.seq_len
            )
        finally:
            detector.close()
        out_path = save_dataset_npz(samples, args.output)
        print(f"Extracted {len(samples)} two-hand samples to {out_path} (skipped {len(skipped)}).")
    elif args.command == "record":
        out_path = record_webcam_samples(
            output_npz=args.output,
            category=args.category,
            label=args.label,
            signer_id=args.signer,
            num_samples=args.samples,
            frames_per_sample=args.seq_len,
        )
        print(f"Recorded two-hand webcam samples to {out_path}.")


if __name__ == "__main__":
    main()
