"""Contextual Fréchet Distance matching in VAE latent space (L_ctx)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch

from miniworld.posttrain.fd_loss import (
    MomentEMA,
    frechet_distance,
    gather_features,
    psd_sqrt,
    world_size,
)

SPACE = "latent_ms"


def pool_latents(z: torch.Tensor) -> torch.Tensor:
    """Summarize each latent ``(B, C, T, H, W)`` into per-channel mean and spatial spread ``(B, T, 2C)``."""
    mean = z.mean(dim=(-2, -1))
    var = z.var(dim=(-2, -1), unbiased=False)
    spread = var.clamp_min(1e-8).sqrt()
    return torch.cat([mean, spread], dim=1).transpose(1, 2)


def latent_detail(z: torch.Tensor) -> torch.Tensor:
    """Per-channel spatial spread of the discrete Laplacian, ``(B, T, C)``."""
    lap = (
        4 * z[..., 1:-1, 1:-1]
        - z[..., :-2, 1:-1]
        - z[..., 2:, 1:-1]
        - z[..., 1:-1, :-2]
        - z[..., 1:-1, 2:]
    )
    return lap.var(dim=(-2, -1), unbiased=False).clamp_min(1e-8).sqrt().transpose(1, 2)


def latent_features(
    z: torch.Tensor, *, window: int = 2, stride: int = 1, drop_first: int = 2
) -> torch.Tensor:
    """Extract concatenated temporal-window features from ``(B, C, T, H, W)`` latents."""
    pooled = pool_latents(z)[:, int(drop_first) :]
    if pooled.shape[1] < window:
        raise ValueError(f"need at least {window} latents after drop_first, got {pooled.shape[1]}")
    per_latent = pooled.shape[-1]
    w = pooled.unfold(1, window, stride).permute(0, 1, 3, 2)
    return w.reshape(-1, window * per_latent)


def centre_on_clips(feats: torch.Tensor, reference: torch.Tensor, batch: int) -> torch.Tensor:
    """Subtract each clip's ground-truth window mean from ``feats``."""
    centre = reference.detach().reshape(batch, -1, reference.shape[-1]).mean(1, keepdim=True)
    return (feats.reshape(batch, -1, feats.shape[-1]) - centre).reshape(feats.shape)


@dataclass
class LatentFDJudge:
    """Reference statistics and running moments for latent-space Fréchet matching."""

    dim: int
    mu_ref: torch.Tensor
    sigma_ref: torch.Tensor
    sigma_ref_sqrt: torch.Tensor
    ema: MomentEMA
    window: int = 2
    stride: int = 1
    drop_first: int = 2
    weight: float = 1.0
    name: str = SPACE
    centred: bool = False
    span: int = 0

    def features(self, latents: torch.Tensor, centre_on: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Extract window features, optionally centered on each clip's ground truth ``centre_on``."""
        feats = self._raw_features(latents)
        if not self.centred:
            return feats
        if centre_on is None:
            raise ValueError("this reference is clip-centred; pass the ground-truth latents as centre_on")
        if centre_on.shape[2] != latents.shape[2]:
            raise ValueError(f"centre_on spans {centre_on.shape[2]} latents, rollout {latents.shape[2]}")
        if self.span and latents.shape[2] != self.span:
            raise ValueError(f"reference was centred over {self.span} latents, got {latents.shape[2]}")
        with torch.no_grad():
            ref = self._raw_features(centre_on)
        return centre_on_clips(feats, ref, latents.shape[0])

    def _raw_features(self, latents: torch.Tensor) -> torch.Tensor:
        return latent_features(
            latents.to(self.mu_ref.device).float(),
            window=self.window,
            stride=self.stride,
            drop_first=self.drop_first,
        )

    def loss(
        self,
        latents: torch.Tensor,
        eps: float = 0.01,
        graded_from: Optional[int] = None,
        centre_on: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, float]:
        """Return scale-normalized Fréchet Distance and its raw detached value."""
        local = self.features(latents, centre_on=centre_on)
        feats = gather_features(local)
        mu_prev = self.ema.mu.detach().clone()
        mu, sigma = self.ema.stats(feats)
        fd = frechet_distance(mu, sigma, self.mu_ref, self.sigma_ref, self.sigma_ref_sqrt)
        self.last_diag = {}
        self._grad_probe = None
        if graded_from is not None:
            self.last_diag = self._diagnose(local, latents.shape[0], mu, sigma, mu_prev, fd, graded_from)
        self.ema.update(feats)
        return world_size() * fd / (fd.detach() + eps), float(fd.detach())

    def graded_mask(self, n_latents: int, batch: int, graded_from: int, device) -> torch.Tensor:
        """Boolean mask of feature rows whose window ends on a graded latent."""
        n_pooled = n_latents - int(self.drop_first)
        n_win = (n_pooled - int(self.window)) // int(self.stride) + 1
        last = int(self.drop_first) + torch.arange(n_win, device=device) * int(self.stride) + int(self.window) - 1
        return (last >= int(graded_from)).repeat(batch)

    def _dims(self) -> Tuple[torch.Tensor, torch.Tensor]:
        per = self.dim // int(self.window)
        c = per // 2
        idx = torch.arange(self.dim, device=self.mu_ref.device)
        is_mean = (idx % per) < c
        return idx[is_mean], idx[~is_mean]

    @torch.no_grad()
    def _diagnose(self, local, batch, mu, sigma, mu_prev, fd, graded_from) -> Dict[str, float]:
        x = local.detach().double()
        n_lat = int(self.drop_first) + (x.shape[0] // max(batch, 1) - 1) * int(self.stride) + int(self.window)
        mask = self.graded_mask(n_lat, batch, graded_from, x.device)
        sums = torch.stack([
            torch.cat([x[mask].sum(0), (x[mask] ** 2).sum(0), mask.sum().double().view(1)]),
            torch.cat([x[~mask].sum(0), (x[~mask] ** 2).sum(0), (~mask).sum().double().view(1)]),
        ])
        if world_size() > 1:
            torch.distributed.all_reduce(sums)
        d = self.dim
        sd = torch.diagonal(self.sigma_ref).clamp_min(1e-12).sqrt()

        def zvec(v):
            return (v - self.mu_ref) / sd

        def rms(v):
            return float(v.pow(2).mean().sqrt())

        out: Dict[str, float] = {}
        means = {}
        for name, row in (("tail", sums[0]), ("head", sums[1])):
            n = float(row[-1])
            if n < 1:
                continue
            m = row[:d] / n
            var = row[d : 2 * d] / n - m * m
            means[name] = m
            out[f"lfd_z_{name}"] = rms(zvec(m))
            out[f"lfd_var_ratio_{name}"] = float(var.sum() / torch.diagonal(self.sigma_ref).sum())
            out[f"lfd_n_{name}"] = n
        mean_dims, spread_dims = self._dims()
        mean_term = float((mu - self.mu_ref).pow(2).sum())
        out["lfd_mean_term"] = mean_term
        out["lfd_cov_term"] = float(fd) - mean_term
        out["lfd_z_mix"] = rms(zvec(mu.detach()))
        out["lfd_z_ema_prev"] = rms(zvec(mu_prev))
        out["lfd_var_ratio_mix"] = float(torch.diagonal(sigma).sum() / torch.diagonal(self.sigma_ref).sum())
        if "tail" in means:
            zt, zm = zvec(means["tail"]), zvec(mu.detach())
            out["lfd_align_mean_tail"] = float(torch.nn.functional.cosine_similarity(zm, zt, dim=0))
            if not self.centred:
                out["lfd_spread_ratio_tail"] = float(means["tail"][spread_dims].mean() / self.mu_ref[spread_dims].mean())
            out["lfd_chan_zmax_tail"] = float(zt[mean_dims].abs().max())
        if "head" in means:
            if not self.centred:
                out["lfd_spread_ratio_head"] = float(means["head"][spread_dims].mean() / self.mu_ref[spread_dims].mean())
            out["lfd_chan_zmax_head"] = float(zvec(means["head"])[mean_dims].abs().max())
        if local.requires_grad:
            probe = {"mask": mask, "x": x, "sd": sd}
            local.register_hook(lambda g, p=probe: p.__setitem__("g", g.detach().double()))
            self._grad_probe = probe
        return out

    @torch.no_grad()
    def grad_diagnostics(self) -> Dict[str, float]:
        probe = getattr(self, "_grad_probe", None)
        if not probe or "g" not in probe:
            return {}
        mask, x, sd, g = probe["mask"], probe["x"], probe["sd"], probe["g"]
        self._grad_probe = None
        if not bool(mask.any()):
            return {}
        descent = -(g[mask].mean(0) * sd)
        toward = -((x[mask].mean(0) - self.mu_ref) / sd)
        per_row = torch.nn.functional.cosine_similarity(-(g[mask] * sd), -((x[mask] - self.mu_ref) / sd), dim=1)
        return {
            "lfd_grad_align_tail": float(torch.nn.functional.cosine_similarity(descent, toward, dim=0)),
            "lfd_grad_align_rows": float(per_row.mean()),
            "lfd_grad_feat_tail": float(g[mask].norm()),
            "lfd_grad_feat_head": float(g[~mask].norm()),
        }


def load_latent_judge(
    stats_path: str,
    device: torch.device,
    *,
    beta: float = 0.99,
    weight: float = 1.0,
) -> LatentFDJudge:
    """Build a ``LatentFDJudge`` from statistics written by ``scripts/latent_fd_ref_stats.py``."""
    ref = np.load(stats_path)
    space = str(ref["space"]) if "space" in ref else SPACE
    if space != SPACE:
        raise ValueError(f"{stats_path} was fitted in {space!r}, not {SPACE!r}")
    mu_ref = torch.from_numpy(ref["mu"]).double().to(device)
    sigma_ref = torch.from_numpy(ref["sigma"]).double().to(device)
    dim = int(mu_ref.shape[0])
    centred = bool(ref["centred"]) if "centred" in ref else False
    return LatentFDJudge(
        dim=dim,
        mu_ref=mu_ref,
        sigma_ref=sigma_ref,
        sigma_ref_sqrt=psd_sqrt(sigma_ref),
        ema=MomentEMA(dim=dim, beta=beta, device=device),
        window=int(ref["window"]),
        stride=int(ref["stride"]),
        drop_first=int(ref["drop_first"]),
        weight=weight,
        centred=centred,
        span=int(ref["span"]) if centred and "span" in ref else 0,
    )


def fit_reference(
    clips: torch.Tensor,
    *,
    window: int = 2,
    stride: int = 1,
    drop_first: int = 2,
    device: Optional[torch.device] = None,
    centred: bool = False,
) -> Dict[str, np.ndarray]:
    """Fit Gaussian moments over real latent clips ``(N, C, T, H, W)``."""
    dev = device or torch.device("cpu")
    dim = window * 2 * clips.shape[1]
    sums = torch.zeros(dim, dtype=torch.float64, device=dev)
    outer = torch.zeros(dim, dim, dtype=torch.float64, device=dev)
    total = 0
    for clip in clips:
        feats = latent_features(
            clip.unsqueeze(0).to(dev).float(), window=window, stride=stride, drop_first=drop_first
        ).double()
        if centred:
            feats = feats - feats.mean(0, keepdim=True)
        sums += feats.sum(0)
        outer += feats.T @ feats
        total += feats.shape[0]
    mu = sums / total
    sigma = (outer - total * mu.unsqueeze(1) * mu.unsqueeze(0)) / (total - 1)
    return {
        "mu": mu.cpu().numpy(),
        "sigma": sigma.cpu().numpy(),
        "space": np.array(SPACE),
        "window": np.array(window),
        "stride": np.array(stride),
        "drop_first": np.array(drop_first),
        "windows": np.array(total),
        "clips": np.array(int(clips.shape[0])),
        "dim": np.array(dim),
        "centred": np.array(bool(centred)),
        "span": np.array(int(clips.shape[2])),
    }


def latent_fd_loss(
    judges: Sequence[LatentFDJudge],
    latents: torch.Tensor,
    graded_from: Optional[int] = None,
    centre_on: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    total = torch.zeros((), device=latents.device)
    logs: Dict[str, float] = {}
    for judge in judges:
        normalised, raw = judge.loss(latents, graded_from=graded_from, centre_on=centre_on)
        total = total + judge.weight * normalised.to(total.device)
        logs[f"fd_{judge.name}"] = raw
        logs.update(judge.last_diag)
    return total, logs
