from __future__ import annotations

import argparse
import gc
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ml.data.dataset import (
    ISLSample,
    SplitDataset,
    generate_synthetic_isl_dataset,
    load_dataset_npz,
    save_dataset_npz,
    split_by_signer,
)
from ml.evaluation.metrics import (
    artifact_size_mb,
    calibrate_confidence_threshold,
    compute_classification_report,
)
from ml.experts.models import (
    NumpyMLPAdapter,
    StaticMLPNet,
    TemporalLSTMNet,
    TorchClassifierAdapter,
    get_device,
)
from ml.experts.selector import ExpertSelector, LoadedExpert
from ml.experts.vocabulary import ALL_CLASSES, CATEGORY_CLASSES
from ml.features.landmarks import (
    FEATURE_SCHEMA_VERSION,
    PRESENCE_DIM,
    STATIC_FEATURE_DIM,
    TWO_HAND_COORD_DIM,
)
from ml.router.router import CATEGORIES, Router
from ml.training.robustness import (
    augment_two_hand_batch,
    compute_balanced_class_weights,
    synthesize_ood_two_hand_batch,
)


@dataclass
class TrainMetrics:
    model_name: str
    device: str
    val_accuracy: float
    test_accuracy: float
    test_macro_f1: float
    train_seconds: float


def _set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _augment_training_data(
    x_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 42,
    copies: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply camera/signer-invariant rotation, mirror, scale, and z jitter to training split."""
    rng = np.random.default_rng(seed)
    return augment_two_hand_batch(
        x_train,
        y_train,
        rng=rng,
        mirror_prob=0.35,
        copies=copies,
    )


def _train_torch_classifier(
    net: nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    classes: tuple[str, ...],
    epochs: int = 35,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    device: torch.device | None = None,
) -> tuple[TorchClassifierAdapter, float, float]:
    """Train a PyTorch classifier on CUDA (when available) with best-val checkpointing."""
    target_device = device or get_device(prefer_cuda=True)
    net = net.to(target_device)

    x_aug, y_aug = _augment_training_data(x_train, y_train)
    train_ds = TensorDataset(
        torch.from_numpy(x_aug.astype(np.float32)),
        torch.from_numpy(y_aug.astype(np.int64)),
    )
    eff_batch = min(batch_size, max(32, len(x_aug) // 8)) if len(x_aug) > 64 else batch_size
    drop_tail = len(x_aug) > eff_batch and (len(x_aug) % eff_batch) == 1
    train_loader = DataLoader(train_ds, batch_size=eff_batch, shuffle=True, drop_last=drop_tail)

    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    class_weights = compute_balanced_class_weights(y_train, len(classes), power=0.75).to(target_device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    ood_gen = torch.Generator(device=target_device)
    ood_gen.manual_seed(42)

    x_val_t = torch.from_numpy(x_val.astype(np.float32)).to(target_device)
    best_val_acc = -1.0
    best_state: dict[str, torch.Tensor] | None = None

    start_time = time.perf_counter()
    for _epoch in range(epochs):
        net.train()
        for bx, by in train_loader:
            bx = bx.to(target_device, non_blocking=True)
            by = by.to(target_device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = net(bx)
            ce_loss = criterion(logits, by)
            if bx.shape[0] >= 4:
                ood_bx = synthesize_ood_two_hand_batch(bx, generator=ood_gen)
                bn_layers = [m for m in net.modules() if isinstance(m, nn.BatchNorm1d)]
                for bn in bn_layers:
                    bn.eval()
                ood_logits = net(ood_bx)
                for bn in bn_layers:
                    bn.train()
                ood_max_p = F.softmax(ood_logits, dim=-1).max(dim=-1).values
                ood_loss = F.relu(ood_max_p - 0.30).mean()
                loss = ce_loss + 0.35 * ood_loss
            else:
                loss = ce_loss
            loss.backward()
            optimizer.step()
        scheduler.step()

        net.eval()
        with torch.inference_mode():
            val_logits = net(x_val_t)
            val_preds = torch.argmax(val_logits, dim=-1).cpu().numpy()
            val_acc = float(accuracy_score(y_val, val_preds))
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    if target_device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start_time

    if best_state is not None:
        net.load_state_dict(best_state)
    adapter = TorchClassifierAdapter(net, classes=classes, device=target_device)
    return adapter, best_val_acc, elapsed


def _subset_router_samples(
    samples: list[ISLSample], max_per_category: int | None = None
) -> list[ISLSample]:
    if max_per_category is None:
        return samples
    buckets: dict[str, list[ISLSample]] = {cat: [] for cat in CATEGORIES}
    for s in samples:
        buckets[s.category].append(s)
    out: list[ISLSample] = []
    for cat in CATEGORIES:
        bucket = buckets[cat]
        if len(bucket) <= max_per_category:
            out.extend(bucket)
        else:
            idxs = np.linspace(0, len(bucket) - 1, num=max_per_category, dtype=int)
            out.extend(bucket[int(i)] for i in idxs)
    return out


def _evaluate_adapter(
    adapter: TorchClassifierAdapter | RandomForestClassifier,
    x: np.ndarray,
    y_true_labels: list[str],
) -> tuple[float, float, float, float, list[str]]:
    from sklearn.metrics import precision_score, recall_score

    probs = adapter.predict_proba(x)
    pred_idx = np.argmax(probs, axis=1)
    y_pred = [str(adapter.classes_[i]) for i in pred_idx]
    acc = float(accuracy_score(y_true_labels, y_pred))
    macro_prec = float(precision_score(y_true_labels, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true_labels, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true_labels, y_pred, average="macro", zero_division=0))
    return acc, macro_prec, macro_rec, macro_f1, y_pred


def _split_samples(
    all_samples: list[ISLSample],
    selected_path: Path,
    seed: int,
) -> SplitDataset:
    splits_json = selected_path.with_suffix(".splits.json")
    if not splits_json.exists():
        return split_by_signer(all_samples, train_ratio=0.65, val_ratio=0.15, seed=seed)

    overrides: dict[str, str] = json.loads(splits_json.read_text(encoding="utf-8"))
    fixed = [s for s in all_samples if s.sample_id in overrides]
    remainder = [s for s in all_samples if s.sample_id not in overrides]

    rem_splits = split_by_signer(remainder, train_ratio=0.65, val_ratio=0.15, seed=seed) if remainder else SplitDataset([], [], [])
    train = list(rem_splits.train) + [s for s in fixed if overrides[s.sample_id] == "train"]
    val = list(rem_splits.val) + [s for s in fixed if overrides[s.sample_id] == "val"]
    test = list(rem_splits.test) + [s for s in fixed if overrides[s.sample_id] == "test"]
    from ml.data.dataset import assert_no_split_leakage

    combined = SplitDataset(train=train, val=val, test=test)
    assert_no_split_leakage(combined)
    return combined


def train_all_cuda(
    artifacts_dir: str | Path = "artifacts",
    datasets_dir: str | Path = "datasets",
    dataset_path: str | Path | None = None,
    extra_dataset_path: str | Path | None = None,
    extra_repeat: int = 8,
    report_path: str | Path | None = None,
    epochs_static: int = 35,
    epochs_seq: int = 45,
    seed: int = 42,
    require_cuda: bool = False,
) -> dict[str, Any]:
    """Train Router, 4 specialized Experts, and Unified Baseline on CUDA and run Experiments A/B/C."""
    _set_seed(seed)
    device = get_device(prefer_cuda=True)
    if require_cuda and device.type != "cuda":
        raise RuntimeError("CUDA requested for training but torch.cuda.is_available() is False.")

    artifacts_root = Path(artifacts_dir)
    datasets_root = Path(datasets_dir)
    artifacts_root.mkdir(parents=True, exist_ok=True)

    # 1. Load real extracted dataset if provided/present, else build synthetic ISL landmarks
    v3_default = datasets_root / "processed" / "real_isl_landmarks_v3.npz"
    v2_default = datasets_root / "processed" / "real_isl_landmarks_v2.npz"
    real_default = v3_default if v3_default.exists() else v2_default
    selected_path = Path(dataset_path) if dataset_path is not None else real_default
    if selected_path.exists():
        all_samples = load_dataset_npz(selected_path)
        dataset_source = str(selected_path)
        dataset_version = f"real-{selected_path.stem}"
    else:
        all_samples = generate_synthetic_isl_dataset(
            recordings_per_class=36,
            num_signers=12,
            seq_len=24,
            seed=seed,
        )
        save_dataset_npz(all_samples, datasets_root / "processed" / "isl_landmarks.npz")
        dataset_source = "synthetic"
        dataset_version = "synthetic-v2.0"

    splits: SplitDataset = _split_samples(all_samples, selected_path=selected_path, seed=seed)
    extra_train_samples: list[ISLSample] = []
    if extra_dataset_path is not None and Path(extra_dataset_path).exists():
        raw_extra = load_dataset_npz(extra_dataset_path)
        for _ in range(max(1, extra_repeat)):
            extra_train_samples.extend(raw_extra)
        splits = SplitDataset(
            train=list(splits.train) + extra_train_samples,
            val=list(splits.val),
            test=list(splits.test),
        )

    metrics_summary: dict[str, Any] = {
        "model_version": "2.0.0",
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "coord_dim": TWO_HAND_COORD_DIM,
        "presence_dim": PRESENCE_DIM,
        "total_feature_dim": STATIC_FEATURE_DIM,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "dataset_source": dataset_source,
        "dataset_version": dataset_version,
        "split_counts": {
            "train": len(splits.train),
            "val": len(splits.val),
            "test": len(splits.test),
        },
        "models": {},
        "confusion_matrices": {},
        "experiments": {},
    }

    # 2. Train Router (RandomForest baseline + CUDA MLP; deploy best to artifacts/router/)
    cat_to_idx = {c: i for i, c in enumerate(CATEGORIES)}
    r_train = _subset_router_samples(splits.train, max_per_category=350)
    x_r_train = np.stack([s.static_features for s in r_train], axis=0)
    y_r_train = np.array([cat_to_idx[s.category] for s in r_train], dtype=np.int64)

    x_r_val = np.stack([s.static_features for s in splits.val], axis=0)
    y_r_val = np.array([cat_to_idx[s.category] for s in splits.val], dtype=np.int64)
    y_r_val_labels = [s.category for s in splits.val]

    x_r_test = np.stack([s.static_features for s in splits.test], axis=0)
    y_r_test_labels = [s.category for s in splits.test]

    rf_start = time.perf_counter()
    rf_router = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1)
    rf_router.fit(x_r_train, [s.category for s in r_train])
    rf_train_time = time.perf_counter() - rf_start
    rf_val_acc, _, _, _, _ = _evaluate_adapter(rf_router, x_r_val, y_r_val_labels)
    rf_test_acc, rf_test_prec, rf_test_rec, rf_test_f1, _ = _evaluate_adapter(
        rf_router, x_r_test, y_r_test_labels
    )

    mlp_router_net = StaticMLPNet(
        input_dim=STATIC_FEATURE_DIM,
        num_classes=len(CATEGORIES),
        hidden_dim=192,
        dropout=0.20,
    )
    mlp_router_adapter, mlp_val_acc, mlp_train_time = _train_torch_classifier(
        mlp_router_net,
        x_r_train,
        y_r_train,
        x_r_val,
        y_r_val,
        classes=CATEGORIES,
        epochs=epochs_static,
        device=device,
    )
    mlp_test_acc, mlp_test_prec, mlp_test_rec, mlp_test_f1, mlp_test_preds = _evaluate_adapter(
        mlp_router_adapter, x_r_test, y_r_test_labels
    )

    use_mlp = mlp_val_acc >= rf_val_acc
    val_router_probs = (
        mlp_router_adapter.predict_proba(x_r_val)
        if use_mlp
        else rf_router.predict_proba(x_r_val)
    )
    val_router_classes = CATEGORIES if use_mlp else tuple(str(c) for c in rf_router.classes_)
    router_cal = calibrate_confidence_threshold(
        val_router_probs,
        y_r_val_labels,
        classes=val_router_classes,
        min_precision=0.85,
        candidate_thresholds=[0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80],
    )

    router_dir = artifacts_root / "router"
    router_dir.mkdir(parents=True, exist_ok=True)
    torch.save(mlp_router_net.state_dict(), router_dir / "router_mlp_cuda.pt")
    mlp_for_joblib = NumpyMLPAdapter(mlp_router_net, classes=CATEGORIES)
    deployed_router_model = mlp_for_joblib if use_mlp else rf_router
    joblib.dump(deployed_router_model, router_dir / "model.joblib")

    router_cfg = {
        "model_version": "2.0.0",
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "coord_dim": TWO_HAND_COORD_DIM,
        "presence_dim": PRESENCE_DIM,
        "threshold": router_cal.threshold,
        "feature_dim": STATIC_FEATURE_DIM,
        "categories": list(CATEGORIES),
        "hand_order": ["left", "right"],
        "preprocessing": {
            "normalization": "wrist_centered_per_hand_max_abs",
            "missing_hand": "zero_padded_with_presence_flag",
            "fallback_order": "right_slot_for_single_hand_wrist_x_for_two_hands",
        },
        "feature_bounds": [-1.0, 1.0],
        "dataset_version": dataset_version,
        "deployed_backend": "torch_mlp" if use_mlp else "random_forest",
        "calibration": {
            "accepted_precision": router_cal.accepted_precision,
            "coverage": router_cal.coverage,
        },
    }
    (router_dir / "config.json").write_text(json.dumps(router_cfg, indent=2), encoding="utf-8")

    metrics_summary["models"]["router_rf"] = {
        "device": "cpu",
        "val_accuracy": round(rf_val_acc, 4),
        "test_accuracy": round(rf_test_acc, 4),
        "test_macro_precision": round(rf_test_prec, 4),
        "test_macro_recall": round(rf_test_rec, 4),
        "test_macro_f1": round(rf_test_f1, 4),
        "train_seconds": round(rf_train_time, 4),
    }
    metrics_summary["models"]["router_cuda_mlp"] = {
        "device": str(device),
        "val_accuracy": round(mlp_val_acc, 4),
        "test_accuracy": round(mlp_test_acc, 4),
        "test_macro_precision": round(mlp_test_prec, 4),
        "test_macro_recall": round(mlp_test_rec, 4),
        "test_macro_f1": round(mlp_test_f1, 4),
        "calibrated_threshold": router_cal.threshold,
        "artifact_size_mb": artifact_size_mb(router_dir),
        "train_seconds": round(mlp_train_time, 4),
    }
    metrics_summary["confusion_matrices"]["router"] = compute_classification_report(
        y_r_test_labels, mlp_test_preds, labels=CATEGORIES
    )

    # 3. Train all 4 specialized Experts on CUDA
    expert_dir_names = {
        "ALPHABET": "alphabet",
        "NUMBER": "numbers",
        "WORD": "words",
        "PHRASE": "phrases",
    }
    loaded_experts: dict[str, LoadedExpert] = {}

    for cat in CATEGORIES:
        classes = CATEGORY_CLASSES[cat]
        label_to_idx = {lbl: i for i, lbl in enumerate(classes)}
        is_seq = cat in ("WORD", "PHRASE")

        tr = [s for s in splits.train if s.category == cat]
        va = [s for s in splits.val if s.category == cat]
        te = [s for s in splits.test if s.category == cat]

        if is_seq:
            x_tr = np.stack([s.sequence_features for s in tr], axis=0)
            x_va = np.stack([s.sequence_features for s in va], axis=0)
            x_te = np.stack([s.sequence_features for s in te], axis=0)
            net: nn.Module = TemporalLSTMNet(
                input_dim=STATIC_FEATURE_DIM,
                num_classes=len(classes),
                hidden_dim=96,
                num_layers=2,
            )
            epochs = epochs_seq
            model_type = "torch_lstm"
            hidden_dim = 96
        else:
            x_tr = np.stack([s.static_features for s in tr], axis=0)
            x_va = np.stack([s.static_features for s in va], axis=0)
            x_te = np.stack([s.static_features for s in te], axis=0)
            net = StaticMLPNet(
                input_dim=STATIC_FEATURE_DIM,
                num_classes=len(classes),
                hidden_dim=256,
                dropout=0.15,
            )
            epochs = epochs_static
            model_type = "torch_mlp"
            hidden_dim = 256

        y_tr = np.array([label_to_idx[s.label] for s in tr], dtype=np.int64)
        y_va = np.array([label_to_idx[s.label] for s in va], dtype=np.int64)
        y_va_labels = [s.label for s in va]
        y_te_labels = [s.label for s in te]

        adapter, val_acc, tr_secs = _train_torch_classifier(
            net,
            x_tr,
            y_tr,
            x_va,
            y_va,
            classes=classes,
            epochs=epochs,
            device=device,
        )
        exp_val_probs = adapter.predict_proba(x_va)
        exp_cal = calibrate_confidence_threshold(
            exp_val_probs,
            y_va_labels,
            classes=classes,
            min_precision=0.85,
            candidate_thresholds=[0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75],
        )
        test_acc, test_prec, test_rec, test_f1, test_preds = _evaluate_adapter(
            adapter, x_te, y_te_labels
        )

        exp_dir = artifacts_root / expert_dir_names[cat]
        exp_dir.mkdir(parents=True, exist_ok=True)
        torch.save(net.state_dict(), exp_dir / "model.pt")
        exp_cfg = {
            "model_version": "2.0.0",
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "coord_dim": TWO_HAND_COORD_DIM,
            "presence_dim": PRESENCE_DIM,
            "category": cat,
            "model_type": model_type,
            "is_sequence": is_seq,
            "input_dim": STATIC_FEATURE_DIM,
            "hidden_dim": hidden_dim,
            "num_layers": 2 if is_seq else 1,
            "threshold": exp_cal.threshold,
            "classes": list(classes),
            "hand_order": ["left", "right"],
            "preprocessing": {
                "normalization": "wrist_centered_per_hand_max_abs",
                "missing_hand": "zero_padded_with_presence_flag",
            },
            "dataset_version": dataset_version,
        }
        (exp_dir / "config.json").write_text(json.dumps(exp_cfg, indent=2), encoding="utf-8")

        loaded_experts[cat] = LoadedExpert.from_artifacts(cat, exp_dir, prefer_cuda=True)
        metrics_summary["models"][f"expert_{expert_dir_names[cat]}"] = {
            "device": str(device),
            "classes": len(classes),
            "val_accuracy": round(val_acc, 4),
            "test_accuracy": round(test_acc, 4),
            "test_macro_precision": round(test_prec, 4),
            "test_macro_recall": round(test_rec, 4),
            "test_macro_f1": round(test_f1, 4),
            "calibrated_threshold": exp_cal.threshold,
            "calibration_coverage": exp_cal.coverage,
            "calibration_rejection_rate": exp_cal.rejection_rate,
            "artifact_size_mb": artifact_size_mb(exp_dir),
            "train_seconds": round(tr_secs, 4),
        }
        metrics_summary["confusion_matrices"][f"expert_{expert_dir_names[cat]}"] = (
            compute_classification_report(y_te_labels, test_preds, labels=classes)
        )

    # 4. Train Unified 61-class Baseline on CUDA (Experiment A)
    all_to_idx = {lbl: i for i, lbl in enumerate(ALL_CLASSES)}
    x_u_tr = np.stack([s.static_features for s in splits.train], axis=0)
    y_u_tr = np.array([all_to_idx[s.label] for s in splits.train], dtype=np.int64)
    x_u_va = np.stack([s.static_features for s in splits.val], axis=0)
    y_u_va = np.array([all_to_idx[s.label] for s in splits.val], dtype=np.int64)
    x_u_te = np.stack([s.static_features for s in splits.test], axis=0)
    y_u_te_labels = [s.label for s in splits.test]

    unified_net = StaticMLPNet(
        input_dim=STATIC_FEATURE_DIM,
        num_classes=len(ALL_CLASSES),
        hidden_dim=192,
    )
    unified_adapter, unified_val_acc, unified_tr_secs = _train_torch_classifier(
        unified_net,
        x_u_tr,
        y_u_tr,
        x_u_va,
        y_u_va,
        classes=ALL_CLASSES,
        epochs=epochs_static,
        device=device,
    )
    unified_dir = artifacts_root / "unified_baseline"
    unified_dir.mkdir(parents=True, exist_ok=True)
    torch.save(unified_net.state_dict(), unified_dir / "model.pt")
    metrics_summary["models"]["unified_61_baseline"] = {
        "device": str(device),
        "classes": len(ALL_CLASSES),
        "val_accuracy": round(unified_val_acc, 4),
        "artifact_size_mb": artifact_size_mb(unified_dir),
        "train_seconds": round(unified_tr_secs, 4),
    }

    # 5. Comparative Evaluation (Experiments A, B, C from Section 12.3)
    t0 = time.perf_counter()
    u_probs = unified_adapter.predict_proba(x_u_te)
    if device.type == "cuda":
        torch.cuda.synchronize()
    exp_a_ms = ((time.perf_counter() - t0) * 1000.0) / len(splits.test)
    u_preds = [str(unified_adapter.classes_[i]) for i in np.argmax(u_probs, axis=1)]
    metrics_summary["experiments"]["A_unified_classifier"] = {
        "accuracy": round(float(accuracy_score(y_u_te_labels, u_preds)), 4),
        "macro_f1": round(
            float(f1_score(y_u_te_labels, u_preds, average="macro", zero_division=0)), 4
        ),
        "avg_latency_ms": round(exp_a_ms, 4),
        "rejection_rate": 0.0,
    }

    router = Router(timeout_seconds=2.0)
    try:
        router.load(router_dir / "model.joblib", router_dir / "config.json")
        selector = ExpertSelector(loaded_experts)

        b_preds: list[str] = []
        b_accepted_true: list[str] = []
        b_accepted_pred: list[str] = []
        b_rejected = 0
        b_router_correct = 0
        t0 = time.perf_counter()
        for s in splits.test:
            r_res = router.route(s.static_features)
            if r_res.category == s.category:
                b_router_correct += 1
            e_res = selector.select_and_predict(
                r_res,
                static_features=s.static_features,
                sequence_features=s.sequence_features,
            )
            if not e_res.accepted or e_res.label is None:
                b_rejected += 1
                b_preds.append("__REJECTED__")
            else:
                b_preds.append(e_res.label)
                b_accepted_true.append(s.label)
                b_accepted_pred.append(e_res.label)
        if device.type == "cuda":
            torch.cuda.synchronize()
        exp_b_ms = ((time.perf_counter() - t0) * 1000.0) / len(splits.test)

        metrics_summary["experiments"]["B_learned_hard_gated_moe"] = {
            "routing_accuracy": round(b_router_correct / len(splits.test), 4),
            "accuracy": round(float(accuracy_score(y_u_te_labels, b_preds)), 4),
            "accepted_accuracy": round(
                float(accuracy_score(b_accepted_true, b_accepted_pred)) if b_accepted_pred else 0.0,
                4,
            ),
            "macro_f1": round(
                float(f1_score(y_u_te_labels, b_preds, average="macro", zero_division=0)), 4
            ),
            "avg_latency_ms": round(exp_b_ms, 4),
            "rejection_rate": round(b_rejected / len(splits.test), 4),
        }

        c_preds: list[str] = []
        c_accepted_true: list[str] = []
        c_accepted_pred: list[str] = []
        c_rejected = 0
        t0 = time.perf_counter()
        for s in splits.test:
            dummy_routing = router.route(s.static_features)
            e_res = selector.select_and_predict(
                dummy_routing,
                static_features=s.static_features,
                sequence_features=s.sequence_features,
                override_category=s.category,
            )
            if not e_res.accepted or e_res.label is None:
                c_rejected += 1
                c_preds.append("__REJECTED__")
            else:
                c_preds.append(e_res.label)
                c_accepted_true.append(s.label)
                c_accepted_pred.append(e_res.label)
        if device.type == "cuda":
            torch.cuda.synchronize()
        exp_c_ms = ((time.perf_counter() - t0) * 1000.0) / len(splits.test)

        metrics_summary["experiments"]["C_context_assisted_moe"] = {
            "accuracy": round(float(accuracy_score(y_u_te_labels, c_preds)), 4),
            "accepted_accuracy": round(
                float(accuracy_score(c_accepted_true, c_accepted_pred)) if c_accepted_pred else 0.0,
                4,
            ),
            "macro_f1": round(
                float(f1_score(y_u_te_labels, c_preds, average="macro", zero_division=0)), 4
            ),
            "avg_latency_ms": round(exp_c_ms, 4),
            "rejection_rate": round(c_rejected / len(splits.test), 4),
        }
    finally:
        router.close()

    out_report = Path(report_path) if report_path is not None else (artifacts_root / "evaluation_report.json")
    out_report.write_text(json.dumps(metrics_summary, indent=2), encoding="utf-8")

    loaded_experts.clear()
    del mlp_router_adapter, mlp_router_net, unified_adapter, unified_net
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    return metrics_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ISL SignSpeak MoE models on CUDA")
    parser.add_argument("--dataset", default=None, help="Optional path to processed .npz dataset")
    parser.add_argument("--report-path", default=None, help="Optional output path for report JSON")
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--datasets-dir", default="datasets")
    parser.add_argument("--epochs-static", type=int, default=35)
    parser.add_argument("--epochs-seq", type=int, default=45)
    parser.add_argument("--cpu", action="store_true", help="Allow CPU fallback if CUDA unavailable")
    args = parser.parse_args()

    summary = train_all_cuda(
        artifacts_dir=args.artifacts_dir,
        datasets_dir=args.datasets_dir,
        dataset_path=args.dataset,
        report_path=args.report_path,
        epochs_static=args.epochs_static,
        epochs_seq=args.epochs_seq,
        require_cuda=not args.cpu,
    )
    print(json.dumps({"models": summary["models"], "experiments": summary["experiments"]}, indent=2))


if __name__ == "__main__":
    main()
