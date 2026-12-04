from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


@dataclass(frozen=True)
class ThresholdCalibrationResult:
    threshold: float
    accepted_precision: float
    coverage: float
    rejection_rate: float


def calibrate_confidence_threshold(
    probs: np.ndarray,
    y_true_labels: list[str],
    classes: tuple[str, ...] | list[str],
    min_precision: float = 0.95,
    default_threshold: float = 0.60,
    candidate_thresholds: list[float] | None = None,
) -> ThresholdCalibrationResult:
    """
    Select the lowest confidence threshold in `candidate_thresholds` that meets
    `min_precision` on accepted validation samples while maximizing coverage.
    """
    if probs.ndim != 2 or probs.shape[0] == 0 or len(y_true_labels) != probs.shape[0]:
        raise ValueError("probs and y_true_labels must be non-empty and aligned.")

    candidates = candidate_thresholds or [round(0.40 + 0.05 * i, 2) for i in range(11)]
    max_conf = np.max(probs, axis=1)
    pred_idx = np.argmax(probs, axis=1)
    pred_labels = np.array([str(classes[i]) for i in pred_idx])
    true_arr = np.array(y_true_labels)
    correct_mask = pred_labels == true_arr

    best_meet: ThresholdCalibrationResult | None = None
    best_fallback: ThresholdCalibrationResult | None = None

    for tau in sorted(candidates):
        accepted = max_conf >= tau
        coverage = float(np.mean(accepted))
        rejection_rate = 1.0 - coverage
        if not np.any(accepted):
            continue
        acc_prec = float(np.mean(correct_mask[accepted]))
        res = ThresholdCalibrationResult(
            threshold=float(tau),
            accepted_precision=round(acc_prec, 4),
            coverage=round(coverage, 4),
            rejection_rate=round(rejection_rate, 4),
        )
        if acc_prec >= min_precision and best_meet is None:
            best_meet = res
        if best_fallback is None or acc_prec > best_fallback.accepted_precision:
            best_fallback = res

    if best_meet is not None:
        return best_meet
    if best_fallback is not None:
        return best_fallback
    return ThresholdCalibrationResult(
        threshold=default_threshold,
        accepted_precision=0.0,
        coverage=0.0,
        rejection_rate=1.0,
    )


def compute_classification_report(
    y_true: list[str],
    y_pred: list[str],
    labels: tuple[str, ...] | list[str],
) -> dict[str, Any]:
    """Compute confusion matrix and per-class precision/recall/F1 summary."""
    label_list = list(labels)
    cm = confusion_matrix(y_true, y_pred, labels=label_list)
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=label_list, zero_division=0
    )
    per_class = {
        label_list[i]: {
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(sup[i]),
        }
        for i in range(len(label_list))
    }
    return {
        "labels": label_list,
        "macro_precision": round(float(np.mean(prec)), 4),
        "macro_recall": round(float(np.mean(rec)), 4),
        "macro_f1": round(float(np.mean(f1)), 4),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
    }


def artifact_size_mb(directory: str | Path) -> float:
    """Return total size in MB of model/config files inside an artifact directory."""
    root = Path(directory)
    if not root.exists():
        return 0.0
    total_bytes = sum(
        p.stat().st_size
        for p in root.rglob("*")
        if p.is_file() and p.name != ".gitkeep"
    )
    return round(total_bytes / (1024.0 * 1024.0), 4)
