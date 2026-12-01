"""Frame-level video evaluation metrics: PSNR, SSIM, LPIPS."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_psnr_series(pred_01: torch.Tensor, gt_01: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Per-frame PSNR (dB) on ``(T, 3, H, W)`` tensors in ``[0, 1]``."""
    pred = pred_01.float().clamp(0.0, 1.0)
    gt = gt_01.float().clamp(0.0, 1.0)
    mse = ((pred - gt) ** 2).mean(dim=(1, 2, 3)).clamp_min(eps)
    return -10.0 * torch.log10(mse)


def _gaussian_kernel_2d(window_size: int = 11, sigma: float = 1.5, channels: int = 3, device=None, dtype=None):
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    kernel = (g[:, None] * g[None, :]).unsqueeze(0).unsqueeze(0)
    return kernel.expand(channels, 1, window_size, window_size).contiguous()


def compute_ssim_series(
    pred_01: torch.Tensor, gt_01: torch.Tensor, window_size: int = 11, sigma: float = 1.5
) -> torch.Tensor:
    """Per-frame SSIM on ``(T, 3, H, W)`` tensors in ``[0, 1]``."""
    pred = pred_01.float().clamp(0.0, 1.0)
    gt = gt_01.float().clamp(0.0, 1.0)
    c = pred.shape[1]
    kernel = _gaussian_kernel_2d(window_size, sigma, c, device=pred.device, dtype=pred.dtype)
    pad = window_size // 2

    mu1 = F.conv2d(pred, kernel, padding=pad, groups=c)
    mu2 = F.conv2d(gt, kernel, padding=pad, groups=c)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2

    sigma1_sq = F.conv2d(pred * pred, kernel, padding=pad, groups=c) - mu1_sq
    sigma2_sq = F.conv2d(gt * gt, kernel, padding=pad, groups=c) - mu2_sq
    sigma12 = F.conv2d(pred * gt, kernel, padding=pad, groups=c) - mu1_mu2

    c1, c2 = 0.01 ** 2, 0.03 ** 2
    num = (2 * mu1_mu2 + c1) * (2 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = num / den.clamp_min(1e-8)
    return ssim_map.mean(dim=(1, 2, 3))


def build_lpips(net: str = "alex", device: Optional[torch.device] = None) -> nn.Module:
    import lpips

    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loss_fn = lpips.LPIPS(net=net, verbose=False).to(dev).eval()
    for p in loss_fn.parameters():
        p.requires_grad_(False)
    return loss_fn


@torch.no_grad()
def compute_lpips_series(
    lpips_fn: nn.Module, pred_01: torch.Tensor, gt_01: torch.Tensor, batch_size: int = 32
) -> torch.Tensor:
    """Per-frame LPIPS on ``(T, 3, H, W)`` tensors in ``[0, 1]``."""
    dev = next(lpips_fn.parameters()).device
    pred = pred_01.float().clamp(0.0, 1.0) * 2.0 - 1.0
    gt = gt_01.float().clamp(0.0, 1.0) * 2.0 - 1.0
    outs: List[torch.Tensor] = []
    t = pred.shape[0]
    for s in range(0, t, batch_size):
        p_b = pred[s : s + batch_size].to(dev)
        g_b = gt[s : s + batch_size].to(dev)
        val = lpips_fn(p_b, g_b).reshape(-1).detach().cpu()
        outs.append(val)
    return torch.cat(outs, dim=0)


@dataclass
class FrameMetrics:
    """Per-frame metric series for one evaluated clip."""

    clip_id: str
    psnr: np.ndarray
    ssim: np.ndarray
    lpips: np.ndarray


@dataclass
class MetricSuite:
    """Reusable evaluator holding the LPIPS network."""

    device: torch.device
    lpips_net: str = "alex"
    _lpips: Optional[nn.Module] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self._lpips = build_lpips(self.lpips_net, device=self.device)

    @torch.no_grad()
    def evaluate_pair(self, clip_id: str, pred_01: torch.Tensor, gt_01: torch.Tensor) -> FrameMetrics:
        """Compute PSNR/SSIM/LPIPS series for one ``(T, 3, H, W)`` clip in ``[0, 1]``."""
        t = min(pred_01.shape[0], gt_01.shape[0])
        p = pred_01[:t].to(self.device, dtype=torch.float32)
        g = gt_01[:t].to(self.device, dtype=torch.float32)
        psnr = compute_psnr_series(p, g).cpu().numpy()
        ssim = compute_ssim_series(p, g).cpu().numpy()
        assert self._lpips is not None
        lp = compute_lpips_series(self._lpips, p, g).cpu().numpy()
        return FrameMetrics(clip_id=clip_id, psnr=psnr, ssim=ssim, lpips=lp)


def aggregate_metrics(
    records: List[FrameMetrics],
    *,
    fps: float = 16.0,
    bucket_seconds: Optional[List[float]] = None,
    skip_context_frames: int = 1,
) -> Dict[str, object]:
    """Summarize per-frame metrics globally and over horizon buckets."""
    assert len(records) > 0, "no records to aggregate"
    min_t = min(len(r.psnr) for r in records)
    s0 = min(skip_context_frames, max(min_t - 1, 0))

    psnr_mat = np.stack([r.psnr[:min_t] for r in records], axis=0)
    ssim_mat = np.stack([r.ssim[:min_t] for r in records], axis=0)
    lpips_mat = np.stack([r.lpips[:min_t] for r in records], axis=0)

    summary: Dict[str, object] = {
        "num_clips": len(records),
        "num_frames": int(min_t),
        "skip_context_frames": int(s0),
        "fps": float(fps),
        "overall": {
            "psnr": float(psnr_mat[:, s0:].mean()),
            "ssim": float(ssim_mat[:, s0:].mean()),
            "lpips": float(lpips_mat[:, s0:].mean()),
        },
        "per_frame": {
            "psnr": psnr_mat.mean(axis=0).tolist(),
            "ssim": ssim_mat.mean(axis=0).tolist(),
            "lpips": lpips_mat.mean(axis=0).tolist(),
        },
    }

    if bucket_seconds:
        buckets: Dict[str, Dict[str, float]] = {}
        prev_f = s0
        for sec in bucket_seconds:
            end_f = min(int(round(sec * fps)), min_t)
            if end_f <= prev_f:
                continue
            key = f"{prev_f / fps:.1f}s-{end_f / fps:.1f}s"
            buckets[key] = {
                "psnr": float(psnr_mat[:, prev_f:end_f].mean()),
                "ssim": float(ssim_mat[:, prev_f:end_f].mean()),
                "lpips": float(lpips_mat[:, prev_f:end_f].mean()),
                "cum_psnr": float(psnr_mat[:, s0:end_f].mean()),
                "cum_ssim": float(ssim_mat[:, s0:end_f].mean()),
                "cum_lpips": float(lpips_mat[:, s0:end_f].mean()),
            }
            prev_f = end_f
        summary["buckets"] = buckets

    return summary
