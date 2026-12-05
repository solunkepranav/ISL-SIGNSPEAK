from __future__ import annotations

import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from ml.data.dataset import ISLSample, load_dataset_npz, save_dataset_npz
from ml.experts.vocabulary import CATEGORY_CLASSES
from ml.features.landmarks import (
    TOTAL_FEATURE_DIM,
    extract_two_hand_features,
    normalize_two_hand_sequence,
)
from ml.preprocessing.extract_landmarks import HandDetectionFrame, MediaPipeHandDetector

HEMG_NAMES: tuple[str, ...] = (
    "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "A", "B", "C", "D", "E", "F", "G", "H", "I",
    "J", "K", "L", "M", "N", "O", "P", "Q", "R",
    "S", "T", "U", "V", "W", "X", "Y", "Z",
)

INCLUDE_FOLDER_MAP: dict[str, tuple[str, str]] = {
    "WORD__Hello": ("WORD", "Hello"),
    "WORD__Thank you": ("WORD", "Thank you"),
    "WORD__Good": ("WORD", "Good"),
    "WORD__Bad": ("WORD", "Bad"),
    "WORD__Friend": ("WORD", "Friend"),
    "WORD__Home": ("WORD", "Home"),
    "PHRASE__How are you": ("PHRASE", "How are you?"),
    "PHRASE__Good morning": ("PHRASE", "Good morning."),
}

# Literal ISL glosses from Mendeley y8vg (excluding empty-hand yes/no and proxy teacher->Friend)
Y8VG_WORD_MAP: dict[str, tuple[str, str]] = {
    "hello": ("WORD", "Hello"),
    "thanks": ("WORD", "Thank you"),
    "sorry": ("WORD", "Sorry"),
    "please": ("WORD", "Please"),
    "water": ("WORD", "Water"),
    "food": ("WORD", "Food"),
    "good": ("WORD", "Good"),
    "bad": ("WORD", "Bad"),
    "house": ("WORD", "Home"),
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
}


def detection_to_vector(
    detection: HandDetectionFrame | None,
    *,
    width: int,
    height: int,
    allow_empty: bool = False,
) -> np.ndarray | None:
    """Serialize a MediaPipe detection into an isotropic 128-dim vector."""
    aspect = float(width) / max(float(height), 1.0)
    if detection is None or not detection.hands:
        if allow_empty:
            return np.zeros((TOTAL_FEATURE_DIM,), dtype=np.float32)
        return None
    return extract_two_hand_features(
        hands=detection.hands,
        handedness=detection.handedness,
        confidences=detection.confidences,
        allow_empty=allow_empty,
        aspect_ratio=aspect,
    )


def _pad_and_upscale(bgr_img: np.ndarray, pad_px: int = 32, target_size: int = 256) -> np.ndarray:
    """Pad tight hand crops symmetrically so edge-cropped wrists remain visible to MediaPipe."""
    padded = cv2.copyMakeBorder(
        bgr_img, pad_px, pad_px, pad_px, pad_px, cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )
    return cv2.resize(padded, (target_size, target_size), interpolation=cv2.INTER_CUBIC)


def _contiguous_split_label(idx: int, total: int) -> str:
    if total <= 2:
        return "train"
    ratio = idx / float(total)
    if ratio < 0.70:
        return "train"
    if ratio < 0.85:
        return "val"
    return "test"


def ingest_realsign_alphabet(
    detector: MediaPipeHandDetector,
    root: Path = Path("datasets/raw/ALPHABET"),
    max_per_class: int = 200,
) -> tuple[list[ISLSample], dict[str, str]]:
    """Ingest RealSign62 A-Z with isotropic aspect ratio and within-source split preservation."""
    samples: list[ISLSample] = []
    splits: dict[str, str] = {}
    for letter in CATEGORY_CLASSES["ALPHABET"]:
        cls_dir = root / letter
        if not cls_dir.exists():
            continue
        imgs = sorted(
            p for p in cls_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )[:max_per_class]
        valid: list[tuple[Path, np.ndarray]] = []
        for p in imgs:
            bgr = cv2.imread(str(p))
            if bgr is None:
                continue
            h, w = bgr.shape[:2]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            det = detector.detect(rgb)
            if det is None or not det.hands:
                # Fallback: light padding for tight border crops
                up = _pad_and_upscale(bgr, pad_px=24, target_size=300)
                det = detector.detect(cv2.cvtColor(up, cv2.COLOR_BGR2RGB))
                vec = detection_to_vector(det, width=300, height=300, allow_empty=False)
            else:
                vec = detection_to_vector(det, width=w, height=h, allow_empty=False)
            if vec is not None:
                valid.append((p, vec))

        total = len(valid)
        for idx, (_p, vec) in enumerate(valid):
            split_tag = _contiguous_split_label(idx, total)
            sid = f"realsign_{split_tag}_{letter}_{idx}"
            seq = np.repeat(vec[None, :], 24, axis=0).astype(np.float32)
            samples.append(
                ISLSample(
                    sample_id=sid,
                    signer_id="unavailable",
                    category="ALPHABET",
                    label=letter,
                    static_features=vec,
                    sequence_features=seq,
                )
            )
            splits[sid] = split_tag
    print(f"RealSign ALPHABET ingested: {len(samples)} samples", flush=True)
    return samples, splits


def ingest_hemg_dataset(
    detector: MediaPipeHandDetector,
    parquet_path: Path = Path("datasets/raw/_downloads/hemg_isl.parquet"),
    max_per_alpha: int = 220,
    max_per_number: int = 180,
) -> tuple[list[ISLSample], dict[str, str]]:
    """Ingest Hemg/Indian_sign_language_dataset (1-9 and A-Z) with border padding."""
    if not parquet_path.exists():
        print(f"Hemg parquet not found at {parquet_path}; skipping.", flush=True)
        return [], {}

    table = pq.read_table(parquet_path)
    raw_labels = table["label"].to_pylist()
    by_class: dict[str, list[int]] = defaultdict(list)
    for row_idx, cls_idx in enumerate(raw_labels):
        by_class[HEMG_NAMES[int(cls_idx)]].append(row_idx)

    samples: list[ISLSample] = []
    splits: dict[str, str] = {}
    for cls_name, row_indices in sorted(by_class.items()):
        is_num = cls_name.isdigit()
        category = "NUMBER" if is_num else "ALPHABET"
        target_max = max_per_number if is_num else max_per_alpha
        step_indices = np.linspace(
            0, len(row_indices) - 1, num=min(len(row_indices), target_max), dtype=int
        )
        chosen = [row_indices[int(k)] for k in step_indices]

        valid_vecs: list[np.ndarray] = []
        for r_idx in chosen:
            img_bytes = table["image"][r_idx].as_py()["bytes"]
            bgr = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            prepped = _pad_and_upscale(bgr, pad_px=32, target_size=256)
            rgb = cv2.cvtColor(prepped, cv2.COLOR_BGR2RGB)
            det = detector.detect(rgb)
            vec = detection_to_vector(det, width=256, height=256, allow_empty=False)
            if vec is not None:
                valid_vecs.append(vec)

        total = len(valid_vecs)
        for idx, vec in enumerate(valid_vecs):
            split_tag = _contiguous_split_label(idx, total)
            sid = f"hemg_{category.lower()}_{split_tag}_{cls_name}_{idx}"
            seq = np.repeat(vec[None, :], 24, axis=0).astype(np.float32)
            samples.append(
                ISLSample(
                    sample_id=sid,
                    signer_id="unavailable",
                    category=category,
                    label=cls_name,
                    static_features=vec,
                    sequence_features=seq,
                )
            )
            splits[sid] = split_tag
        print(f"  Hemg {category} {cls_name}: {total} detected", flush=True)

    print(f"Hemg total ingested: {len(samples)} samples", flush=True)
    return samples, splits


def ingest_islrtc_numbers_clean(
    detector: MediaPipeHandDetector,
    root: Path = Path("datasets/raw/islrtc_numbers"),
) -> tuple[list[ISLSample], dict[str, str]]:
    """Ingest ISLRTC 0-9 videos trimmed to active middle gesture window with true 16:9 aspect."""
    if not root.exists():
        return [], {}
    samples: list[ISLSample] = []
    splits: dict[str, str] = {}
    for d in range(10):
        vid = root / f"digit_{d}.mp4"
        if not vid.exists():
            continue
        cap = cv2.VideoCapture(str(vid))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if total_frames <= 0 or w <= 0 or h <= 0:
            cap.release()
            continue

        # Trim idle hands at start/end of video clip; keep extra active span for digit 0
        lo, hi = (0.26, 0.74) if d == 0 else (0.34, 0.66)
        start_f = int(total_frames * lo)
        end_f = max(start_f + 1, int(total_frames * hi))
        target_n = 36 if d == 0 else 20
        frame_indices = np.linspace(start_f, end_f - 1, num=min(target_n, end_f - start_f), dtype=int)

        vecs: list[np.ndarray] = []
        for f_idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_idx))
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            det = detector.detect(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            vec = detection_to_vector(det, width=w, height=h, allow_empty=False)
            if vec is not None:
                vecs.append(vec)
        cap.release()

        tot = len(vecs)
        for idx, vec in enumerate(vecs):
            split_tag = _contiguous_split_label(idx, tot)
            sid = f"islrtc_{split_tag}_{d}_{idx}"
            seq = np.repeat(vec[None, :], 24, axis=0).astype(np.float32)
            samples.append(
                ISLSample(
                    sample_id=sid,
                    signer_id="unavailable",
                    category="NUMBER",
                    label=str(d),
                    static_features=vec,
                    sequence_features=seq,
                )
            )
            splits[sid] = split_tag
    print(f"ISLRTC trimmed numbers ingested: {len(samples)} samples", flush=True)
    return samples, splits


def ingest_include_videos(
    detector: MediaPipeHandDetector,
    root: Path = Path("datasets/raw/INCLUDE"),
) -> tuple[list[ISLSample], dict[str, str]]:
    """Ingest multi-signer AI4Bharat INCLUDE videos for target WORD and PHRASE classes."""
    if not root.exists():
        return [], {}
    samples: list[ISLSample] = []
    splits: dict[str, str] = {}

    for folder_name, (category, label) in INCLUDE_FOLDER_MAP.items():
        folder = root / folder_name
        if not folder.exists():
            continue
        videos = sorted(
            p for p in folder.iterdir()
            if p.suffix.lower() in {".mov", ".mp4", ".avi"}
        )
        cls_count = 0
        for v_idx, vid in enumerate(videos):
            split_tag = _contiguous_split_label(v_idx, len(videos))
            cap = cv2.VideoCapture(str(vid))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if total_frames < 8 or w <= 0 or h <= 0:
                cap.release()
                continue

            lo = int(total_frames * 0.15)
            hi = max(lo + 1, int(total_frames * 0.85))
            sample_idxs = np.linspace(lo, hi - 1, num=24, dtype=int)
            target_set = set(sample_idxs.tolist())
            max_needed = int(sample_idxs[-1])
            frame_vecs: list[np.ndarray] = []
            for cur_idx in range(max_needed + 1):
                if not cap.grab():
                    break
                if cur_idx not in target_set:
                    continue
                ok, bgr = cap.retrieve()
                if not ok or bgr is None:
                    continue
                ih, iw = bgr.shape[:2]
                roi = bgr[int(ih * 0.04) : int(ih * 0.92), int(iw * 0.20) : int(iw * 0.80)]
                rh, rw = roi.shape[:2]
                det = detector.detect(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
                vec = detection_to_vector(det, width=rw, height=rh, allow_empty=True)
                if vec is not None:
                    frame_vecs.append(vec)
            cap.release()

            if not frame_vecs:
                continue
            active_vecs = [v for v in frame_vecs if float(np.max(v[126:128])) > 0.5]
            if len(active_vecs) < 4:
                continue

            seq = normalize_two_hand_sequence(np.stack(frame_vecs, axis=0), target_length=24)
            # Pick up to 3 evenly spaced active frames from the peak middle segment
            mid_start = len(active_vecs) // 4
            mid_end = max(mid_start + 1, (3 * len(active_vecs)) // 4)
            mid_pool = active_vecs[mid_start:mid_end] or active_vecs
            snap_idxs = sorted({0, len(mid_pool) // 2, len(mid_pool) - 1})
            for s_i, idx_in_pool in enumerate(snap_idxs):
                static_vec = mid_pool[idx_in_pool]
                sid = f"include_{split_tag}_{label}_{v_idx}_{s_i}".replace(" ", "_")
                samples.append(
                    ISLSample(
                        sample_id=sid,
                        signer_id=f"include_{folder_name}_{v_idx:02d}",
                        category=category,
                        label=label,
                        static_features=static_vec,
                        sequence_features=seq,
                    )
                )
                splits[sid] = split_tag
                cls_count += 1
        print(f"  INCLUDE {category} '{label}': {cls_count} samples across {len(videos)} videos", flush=True)

    return samples, splits


def ingest_mendeley_cleaned(
    detector: MediaPipeHandDetector,
    downloads_dir: Path = Path("datasets/raw/_downloads"),
    max_w7fg_per_class: int = 18,
) -> tuple[list[ISLSample], dict[str, str]]:
    """Ingest Mendeley y8vg and w7fg datasets with isotropic 4:3 aspect ratio and burst caps."""
    samples: list[ISLSample] = []
    splits: dict[str, str] = {}
    aspect_4_3 = 640.0 / 480.0

    y8_zip = downloads_dir / "y8vg69brn2_phrases.zip"
    if y8_zip.exists():
        with zipfile.ZipFile(y8_zip) as zf:
            grouped: dict[tuple[str, str], list[str]] = defaultdict(list)
            for name in sorted(zf.namelist()):
                if not name.endswith(".npy"):
                    continue
                parts = name.split("/")
                if len(parts) == 4 and parts[1] in Y8VG_WORD_MAP:
                    grouped[(parts[1], parts[2])].append(name)

            by_cls_seqs: dict[str, list[tuple[str, list[str]]]] = defaultdict(list)
            for (raw_cls, seq_id), frames in sorted(grouped.items()):
                by_cls_seqs[raw_cls].append((seq_id, frames))

            for raw_cls, seq_items in sorted(by_cls_seqs.items()):
                category, label = Y8VG_WORD_MAP[raw_cls]
                for s_idx, (seq_id, frames) in enumerate(seq_items):
                    split_tag = _contiguous_split_label(s_idx, len(seq_items))
                    sorted_f = sorted(frames, key=lambda n: int(Path(n).stem))
                    frame_vecs: list[np.ndarray] = []
                    for n in sorted_f:
                        arr = np.load(io.BytesIO(zf.read(n)))
                        lh = arr[1536:1599].reshape(21, 3)
                        rh = arr[1599:1662].reshape(21, 3)
                        l_arg = lh if np.any(lh != 0.0) else None
                        r_arg = rh if np.any(rh != 0.0) else None
                        vec = extract_two_hand_features(
                            left_hand=l_arg,
                            right_hand=r_arg,
                            allow_empty=True,
                            aspect_ratio=aspect_4_3,
                        )
                        frame_vecs.append(vec)
                    active = [v for v in frame_vecs if float(np.max(v[126:128])) > 0.5]
                    if not active:
                        continue
                    seq = normalize_two_hand_sequence(np.stack(frame_vecs, axis=0), target_length=24)
                    static_vec = active[len(active) // 2]
                    sid = f"y8vg_{split_tag}_{raw_cls}_{seq_id}"
                    samples.append(
                        ISLSample(
                            sample_id=sid,
                            signer_id=f"y8vg_{raw_cls}_{seq_id}",
                            category=category,
                            label=label,
                            static_features=static_vec,
                            sequence_features=seq,
                        )
                    )
                    splits[sid] = split_tag

    w7_zip = downloads_dir / "w7fgy7jvs8_words_phrases.zip"
    if w7_zip.exists():
        with zipfile.ZipFile(w7_zip) as zf:
            by_folder: dict[str, list[str]] = defaultdict(list)
            for name in sorted(zf.namelist()):
                if not name.lower().endswith((".png", ".jpg", ".jpeg")):
                    continue
                parts = name.split("/")
                if len(parts) >= 3 and parts[1].lower() in W7FG_MAP:
                    by_folder[parts[1].lower()].append(name)

            for raw_cls, names in sorted(by_folder.items()):
                category, label = W7FG_MAP[raw_cls]
                # Spaced frames across the 40-frame recording to avoid near-duplicate burst overfitting
                step_idxs = np.linspace(0, len(names) - 1, num=min(len(names), max_w7fg_per_class), dtype=int)
                valid_vecs: list[np.ndarray] = []
                for k in step_idxs:
                    bgr = cv2.imdecode(np.frombuffer(zf.read(names[int(k)]), np.uint8), cv2.IMREAD_COLOR)
                    if bgr is None:
                        continue
                    h, w = bgr.shape[:2]
                    det = detector.detect(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    vec = detection_to_vector(det, width=w, height=h, allow_empty=False)
                    if vec is not None:
                        valid_vecs.append(vec)
                if len(valid_vecs) < 3:
                    continue
                for idx, vec in enumerate(valid_vecs):
                    split_tag = _contiguous_split_label(idx, len(valid_vecs))
                    lo = max(0, idx - 3)
                    hi = min(len(valid_vecs), idx + 4)
                    seq = normalize_two_hand_sequence(
                        np.stack(valid_vecs[lo:hi], axis=0), target_length=24
                    )
                    sid = f"w7fg_{split_tag}_{raw_cls}_{idx}".replace(" ", "_")
                    samples.append(
                        ISLSample(
                            sample_id=sid,
                            signer_id="unavailable",
                            category=category,
                            label=label,
                            static_features=vec,
                            sequence_features=seq,
                        )
                    )
                    splits[sid] = split_tag

    print(f"Mendeley cleaned ingested: {len(samples)} samples", flush=True)
    return samples, splits


def build_clean_v3_dataset(
    out_npz: Path = Path("datasets/processed/real_isl_landmarks_v3.npz"),
) -> None:
    detector_alpha = MediaPipeHandDetector(
        model_path="artifacts/mediapipe/hand_landmarker.task",
        num_hands=2,
        min_detection_confidence=0.25,
    )
    detector_video = MediaPipeHandDetector(
        model_path="artifacts/mediapipe/hand_landmarker.task",
        num_hands=2,
        min_detection_confidence=0.35,
    )

    cache_dir = out_npz.parent / "_cache_v3"
    cache_dir.mkdir(parents=True, exist_ok=True)
    all_samples: list[ISLSample] = []
    all_splits: dict[str, str] = {}

    stages = (
        ("realsign", ingest_realsign_alphabet, detector_alpha),
        ("hemg", ingest_hemg_dataset, detector_alpha),
        ("islrtc", ingest_islrtc_numbers_clean, detector_video),
        ("include", ingest_include_videos, detector_alpha),
        ("mendeley", ingest_mendeley_cleaned, detector_video),
    )
    try:
        for stage_name, fn, det in stages:
            stage_npz = cache_dir / f"{stage_name}.npz"
            stage_splits = cache_dir / f"{stage_name}.splits.json"
            if stage_npz.exists() and stage_splits.exists():
                s_list = load_dataset_npz(stage_npz)
                sp_map = json.loads(stage_splits.read_text(encoding="utf-8"))
                print(f"Loaded cached {stage_name}: {len(s_list)} samples", flush=True)
            else:
                s_list, sp_map = fn(det)
                if s_list:
                    save_dataset_npz(s_list, stage_npz)
                    stage_splits.write_text(json.dumps(sp_map), encoding="utf-8")
            all_samples.extend(s_list)
            all_splits.update(sp_map)
    finally:
        detector_alpha.close()
        detector_video.close()

    saved = save_dataset_npz(all_samples, out_npz)
    splits_path = out_npz.with_suffix(".splits.json")
    splits_path.write_text(json.dumps(all_splits), encoding="utf-8")
    print(f"Saved {len(all_samples)} clean v3 ISL samples -> {saved}", flush=True)


if __name__ == "__main__":
    build_clean_v3_dataset()
