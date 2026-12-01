"""Horizon-binned metrics for long rollouts: CLIP-FD, FVD, brightness, chunk-boundary flicker, PSNR.

All functions take uint8 frames ``(T, H, W, 3)``. Per-rollout statistics are computed by
:func:`rollout_stats` and pooled across rollouts by :func:`aggregate`, so the expensive
feature extraction runs once per rollout and can be cached.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy import linalg

# Frame bins of the paper (0-indexed, half-open): pretraining horizon, then increasingly far.
DEFAULT_BINS: Tuple[Tuple[int, int], ...] = (
    (0, 253), (253, 509), (509, 1021), (1021, 1789), (1789, 2997), (2997, 4001),
)
CLIP_FRAME_STRIDE = 8
FVD_WINDOW = 16
FLICKER_BLOCK = 16


def bin_name(b: Tuple[int, int]) -> str:
    return f"{b[0] + 1}-{b[1]}"


def frechet_distance(a: np.ndarray, b: np.ndarray, eps: float = 1e-6) -> float:
    """FD between the Gaussians fitted to feature sets ``a`` and ``b``."""
    a, b = a.astype(np.float64), b.astype(np.float64)
    mu_a, mu_b = a.mean(0), b.mean(0)
    sig_a, sig_b = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean, _ = linalg.sqrtm(sig_a @ sig_b, disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sig_a.shape[0]) * eps
        covmean = linalg.sqrtm((sig_a + offset) @ (sig_b + offset))
    covmean = covmean.real
    return float(((mu_a - mu_b) ** 2).sum() + np.trace(sig_a + sig_b - 2.0 * covmean))


def luma(frames_u8: np.ndarray) -> np.ndarray:
    f = frames_u8.astype(np.float32) / 255.0
    return 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]


def pooled_luma(frames_u8: np.ndarray, block: int = FLICKER_BLOCK) -> np.ndarray:
    y = torch.from_numpy(luma(frames_u8)).unsqueeze(1)
    return F.avg_pool2d(y, block).squeeze(1).numpy()


def latent_of_frame(f: np.ndarray) -> np.ndarray:
    """Wan VAE: latent 0 decodes to frame 0, latent k >= 1 to frames 4k-3 .. 4k."""
    return np.where(f == 0, 0, (f - 1) // 4 + 1)


def flicker_terms(frames_u8: np.ndarray, start: int, chunk_latents: int = 2) -> Dict[str, np.ndarray]:
    """Absolute pooled-luma change for frame pairs, split into chunk-boundary and within-latent pairs."""
    y = pooled_luma(frames_u8)
    diff = np.abs(y[1:] - y[:-1]).mean(axis=(1, 2))
    f_next = np.arange(start + 1, start + len(frames_u8))
    lat_prev, lat_next = latent_of_frame(f_next - 1), latent_of_frame(f_next)
    boundary = (lat_prev // chunk_latents) != (lat_next // chunk_latents)
    within = lat_prev == lat_next
    return {"boundary": diff[boundary], "within": diff[within]}


def psnr_series(pred_u8: np.ndarray, gt_u8: np.ndarray) -> np.ndarray:
    p = pred_u8.astype(np.float32) / 255.0
    g = gt_u8.astype(np.float32) / 255.0
    mse = ((p - g) ** 2).mean(axis=(1, 2, 3))
    return 10.0 * np.log10(1.0 / np.maximum(mse, 1e-10))


@torch.no_grad()
def vit_features(model, mean, std, hw, frames_u8: np.ndarray, device, batch: int = 64) -> np.ndarray:
    """Pre-projection CLS features of a frozen ViT (e.g. CLIP ViT-B/16), as in eval_selfroll_ckpt.py."""
    m = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    s = torch.tensor(std, device=device).view(1, 3, 1, 1)
    out: List[np.ndarray] = []
    for i in range(0, len(frames_u8), batch):
        x = torch.from_numpy(frames_u8[i : i + batch]).to(device).permute(0, 3, 1, 2).float() / 255.0
        x = F.interpolate(x, size=hw, mode="bilinear", antialias=True)
        out.append(model.forward_features((x - m) / s)[:, 0].float().cpu().numpy())
    return np.concatenate(out, 0)


@torch.no_grad()
def i3d_features(i3d, frames_u8: np.ndarray, starts: Sequence[int], device, batch: int = 8) -> np.ndarray:
    """I3D features of 16-frame windows starting at ``starts``."""
    from miniworld.eval.fvd import extract_i3d_features

    if len(starts) == 0:
        return np.zeros((0, 400), dtype=np.float32)
    clips = np.stack([frames_u8[s : s + FVD_WINDOW] for s in starts])
    out = []
    for i in range(0, len(clips), batch):
        x = torch.from_numpy(clips[i : i + batch]).permute(0, 1, 4, 2, 3).float() / 255.0
        out.append(extract_i3d_features(i3d, x, batch_size=batch))
    return np.concatenate(out, 0)


def rollout_stats(
    pred_u8: np.ndarray,
    gt_u8: np.ndarray,
    *,
    clip,
    i3d,
    device,
    bins: Sequence[Tuple[int, int]] = DEFAULT_BINS,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Per-bin features and statistics of one rollout against its aligned ground truth."""
    model, mean, std, hw = clip
    out: Dict[str, Dict[str, np.ndarray]] = {}
    for b in bins:
        s, e = b[0], min(b[1], len(pred_u8))
        if e <= s:
            continue
        p, g = pred_u8[s:e], gt_u8[s:e]
        idx = np.arange(0, e - s, CLIP_FRAME_STRIDE)
        starts = list(range(0, e - s - FVD_WINDOW + 1, FVD_WINDOW))
        fp, fg = flicker_terms(p, s), flicker_terms(g, s)
        out[bin_name(b)] = {
            "clip_pred": vit_features(model, mean, std, hw, p[idx], device),
            "clip_gt": vit_features(model, mean, std, hw, g[idx], device),
            "i3d_pred": i3d_features(i3d, p, starts, device),
            "i3d_gt": i3d_features(i3d, g, starts, device),
            "luma_pred": np.array([luma(p).mean()]),
            "luma_gt": np.array([luma(g).mean()]),
            "flicker_pred": np.array([fp["boundary"].mean() / max(fp["within"].mean(), 1e-8)]),
            "flicker_gt": np.array([fg["boundary"].mean() / max(fg["within"].mean(), 1e-8)]),
            "psnr": psnr_series(p, g),
        }
    return out


def aggregate(per_rollout: Sequence[Dict[str, Dict[str, np.ndarray]]], clip_ref: np.ndarray) -> Dict[str, Dict[str, float]]:
    """Pool per-rollout statistics into the per-bin table entries."""
    names = list(per_rollout[0].keys())
    table: Dict[str, Dict[str, float]] = {}
    for name in names:
        rows = [r[name] for r in per_rollout if name in r]
        cat = lambda k: np.concatenate([r[k] for r in rows], 0)  # noqa: E731
        luma_p, luma_g = cat("luma_pred"), cat("luma_gt")
        table[name] = {
            "clip_fd": frechet_distance(cat("clip_pred"), clip_ref),
            "clip_fd_gt": frechet_distance(cat("clip_gt"), clip_ref),
            "fvd": frechet_distance(cat("i3d_pred"), cat("i3d_gt")),
            "brightness": float(luma_p.mean() / luma_g.mean()),
            "brightness_median_rollout": float(np.median(luma_p / luma_g)),
            "flicker": float(np.exp(np.log(cat("flicker_pred")).mean())),
            "flicker_gt": float(np.exp(np.log(cat("flicker_gt")).mean())),
            "psnr": float(cat("psnr").mean()),
            "num_rollouts": len(rows),
            "num_clip_frames": int(cat("clip_pred").shape[0]),
            "num_fvd_windows": int(cat("i3d_pred").shape[0]),
        }
    return table
