"""Fréchet Video Distance (FVD) with the StyleGAN-V TorchScript I3D backbone."""

from __future__ import annotations

import os
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

DEFAULT_I3D_PATH = os.environ.get("I3D_WEIGHTS_PATH", "weights/i3d_torchscript.pt")
FVD_CLIP_FRAMES = 16
I3D_SPATIAL = 224


def load_i3d(weights_path: str = DEFAULT_I3D_PATH, device: Optional[torch.device] = None) -> torch.jit.ScriptModule:
    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"I3D TorchScript weights not found at {weights_path}. "
            "Set I3D_WEIGHTS_PATH or pass --i3d_weights."
        )
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = torch.jit.load(weights_path, map_location=dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _preprocess_fvd_clip(clip_01: torch.Tensor) -> torch.Tensor:
    """Resize a ``(B, T, 3, H, W)`` clip in ``[0, 1]`` to ``(B, 3, T, 224, 224)`` for I3D."""
    b, t, c, h, w = clip_01.shape
    assert c == 3, f"expected 3 channels, got {c}"
    flat = clip_01.reshape(b * t, c, h, w).clamp(0.0, 1.0)
    resized = F.interpolate(flat, size=(I3D_SPATIAL, I3D_SPATIAL), mode="bilinear", align_corners=False)
    return resized.reshape(b, t, c, I3D_SPATIAL, I3D_SPATIAL).permute(0, 2, 1, 3, 4).contiguous()


@torch.no_grad()
def extract_i3d_features(
    i3d: torch.jit.ScriptModule,
    clips_01: torch.Tensor,
    *,
    batch_size: int = 8,
) -> np.ndarray:
    """Compute 400-D I3D features for ``(N, T, 3, H, W)`` clips in ``[0, 1]``."""
    assert clips_01.ndim == 5 and clips_01.shape[2] == 3, f"bad shape {tuple(clips_01.shape)}"
    assert clips_01.shape[1] >= 9, f"I3D requires T>=9, got {clips_01.shape[1]}"
    dev = next(i3d.parameters()).device
    feats: List[np.ndarray] = []
    n = clips_01.shape[0]
    for start in range(0, n, batch_size):
        sub = clips_01[start : start + batch_size].to(dev, dtype=torch.float32)
        inp = _preprocess_fvd_clip(sub)
        out = i3d(inp, rescale=False, resize=False, return_features=True)
        feats.append(out.detach().float().cpu().numpy())
    return np.concatenate(feats, axis=0)


def _compute_stats(feats: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    assert feats.ndim == 2 and feats.shape[0] >= 2, (
        f"Need at least 2 feature vectors of shape (N, D) for FVD, got {feats.shape}"
    )
    feats64 = feats.astype(np.float64)
    mu = feats64.mean(axis=0)
    sigma = np.cov(feats64, rowvar=False)
    return mu, sigma


def frechet_distance(
    mu1: np.ndarray, sigma1: np.ndarray, mu2: np.ndarray, sigma2: np.ndarray, eps: float = 1e-6
) -> float:
    from scipy import linalg

    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    tr_covmean = float(np.trace(covmean))
    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2.0 * tr_covmean)


def compute_fvd(real_feats: np.ndarray, fake_feats: np.ndarray) -> float:
    mu_r, sig_r = _compute_stats(real_feats)
    mu_f, sig_f = _compute_stats(fake_feats)
    return frechet_distance(mu_f, sig_f, mu_r, sig_r)
