from __future__ import annotations

import numpy as np
import torch

from ml.features.landmarks import SINGLE_HAND_DIM, TWO_HAND_COORD_DIM


def _transform_single_copy(
    x: np.ndarray,
    *,
    rng: np.random.Generator,
    mirror_prob: float,
) -> np.ndarray:
    """Apply camera/signer-invariant geometric augmentations to static (N,128) or seq (N,T,128)."""
    is_seq = x.ndim == 3
    arr = x.copy()
    if not is_seq:
        arr = arr[:, None, :]  # (N, 1, 128)

    n, t, _d = arr.shape
    coords = arr[:, :, :TWO_HAND_COORD_DIM].reshape(n, t, 2, 21, 3)
    pres = arr[:, :, TWO_HAND_COORD_DIM:].copy()  # (N, T, 2)

    # 1. Per-sample horizontal mirror (left <-> right hand slot + x-negation)
    do_mirror = rng.random(n) < mirror_prob
    if np.any(do_mirror):
        coords[do_mirror] = coords[do_mirror][:, :, ::-1, :, :]
        coords[do_mirror, :, :, :, 0] *= -1.0
        pres[do_mirror] = pres[do_mirror][:, :, ::-1]

    # 2. Per-sample 2D rotation + isotropic (x,y) scale + monocular z scaling
    angles = rng.uniform(-0.22, 0.22, size=(n, 1, 1, 1, 1)).astype(np.float32)  # ~ +/- 12.6 deg
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)
    xy_scale = rng.uniform(0.92, 1.08, size=(n, 1, 1, 1, 1)).astype(np.float32)
    z_scale = rng.uniform(0.40, 1.25, size=(n, 1, 1, 1, 1)).astype(np.float32)

    cx = coords[:, :, :, :, 0:1]
    cy = coords[:, :, :, :, 1:2]
    cz = coords[:, :, :, :, 2:3]

    rx = (cx * cos_a - cy * sin_a) * xy_scale
    ry = (cx * sin_a + cy * cos_a) * xy_scale
    rz = cz * z_scale
    coords = np.concatenate([rx, ry, rz], axis=-1)

    # 3. Small Gaussian coordinate jitter + preserve zeroed wrist & absent hands
    noise = rng.normal(0.0, 0.012, size=coords.shape).astype(np.float32)
    coords = coords + noise
    coords[:, :, :, 0, :] = 0.0  # wrist stays at origin

    mask = (pres > 0.5).astype(np.float32)[:, :, :, None, None]
    coords = np.clip(coords * mask, -1.0, 1.0)

    out = np.concatenate(
        [coords.reshape(n, t, TWO_HAND_COORD_DIM), pres],
        axis=-1,
    ).astype(np.float32)
    return out if is_seq else out[:, 0, :]


def augment_two_hand_batch(
    x: np.ndarray,
    y: np.ndarray,
    *,
    rng: np.random.Generator,
    mirror_prob: float = 0.35,
    copies: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Return [original, aug_1, ..., aug_k] preserving binary hand-presence schema."""
    xs = [x.astype(np.float32)]
    ys = [y.astype(np.int64)]
    for _ in range(copies):
        xs.append(_transform_single_copy(x, rng=rng, mirror_prob=mirror_prob))
        ys.append(y.astype(np.int64))
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def synthesize_ood_two_hand_batch(
    x_real: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """
    Synthesize anatomically scrambled / uniform-random out-of-distribution hands matching
    the shape and active-hand mask of `x_real` for uniform-entropy OOD regularization.
    """
    is_seq = x_real.ndim == 3
    if not is_seq:
        x_view = x_real.unsqueeze(1)
    else:
        x_view = x_real

    b, t, _d = x_view.shape
    device = x_view.device
    pres = x_view[:, :, TWO_HAND_COORD_DIM:]

    # Synthesize out-of-distribution hand geometries: uniform clouds & stretched collapsed poses
    half = b // 2
    ood_coords = torch.empty((b, t, 2, 21, 3), device=device, dtype=torch.float32)
    if half > 0:
        ood_coords[:half].uniform_(-0.9, 0.9, generator=generator)
    if b - half > 0:
        # Degenerate stretched / inverted landmarks far from natural finger proportions
        ood_coords[half:].normal_(0.0, 0.55, generator=generator)

    ood_coords[:, :, :, 0, :] = 0.0
    mask = (pres > 0.5).float().unsqueeze(-1).unsqueeze(-1)
    ood_coords = torch.clamp(ood_coords * mask, -1.0, 1.0)
    out = torch.cat([ood_coords.reshape(b, t, SINGLE_HAND_DIM * 2), pres], dim=-1)
    return out if is_seq else out[:, 0, :]


def compute_balanced_class_weights(
    y: np.ndarray,
    num_classes: int,
    *,
    power: float = 0.75,
    max_weight: float = 6.0,
) -> torch.Tensor:
    """Compute tempered inverse-frequency class weights normalized around 1.0."""
    counts = np.bincount(y.astype(np.int64), minlength=num_classes).astype(np.float64)
    present = counts > 0
    weights = np.ones((num_classes,), dtype=np.float32)
    if np.any(present):
        total = float(np.sum(counts))
        n_present = float(np.sum(present))
        raw = np.zeros((num_classes,), dtype=np.float64)
        raw[present] = (total / (n_present * counts[present])) ** power
        raw[present] /= float(np.mean(raw[present]))
        raw[present] = np.clip(raw[present], 0.25, max_weight)
        weights = raw.astype(np.float32)
        weights[~present] = 1.0
    return torch.from_numpy(weights)
