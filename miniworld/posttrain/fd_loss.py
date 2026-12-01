"""Perceptual Fréchet Distance matching (L_real) and differentiable matrix-sqrt solver."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def world_size() -> int:
    return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1


class _DifferentiableAllGather(torch.autograd.Function):
    """All-gather that routes each rank's gradient back to its own slice."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        ctx.rank = dist.get_rank()
        ctx.count = x.shape[0]
        buffer = [torch.empty_like(x) for _ in range(dist.get_world_size())]
        dist.all_gather(buffer, x.contiguous())
        return torch.cat(buffer, dim=0)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        return grad[ctx.rank * ctx.count : (ctx.rank + 1) * ctx.count]


def gather_features(feats: torch.Tensor) -> torch.Tensor:
    """Pool features across ranks while keeping local gradients."""
    return _DifferentiableAllGather.apply(feats) if world_size() > 1 else feats


def psd_sqrt(sigma: torch.Tensor) -> torch.Tensor:
    """Symmetric square root of a PSD matrix."""
    sigma = 0.5 * (sigma + sigma.T)
    evals, evecs = torch.linalg.eigh(sigma.double())
    return (evecs * evals.clamp_min(0).sqrt()) @ evecs.T


def trace_term(sigma: torch.Tensor, sigma_ref: torch.Tensor, sigma_ref_sqrt: torch.Tensor) -> torch.Tensor:
    """Compute ``tr(S) + tr(S_r) - 2 tr((S_r^{1/2} S S_r^{1/2})^{1/2})`` via eigenvalues."""
    m = sigma_ref_sqrt @ sigma @ sigma_ref_sqrt
    m = 0.5 * (m + m.T)
    evals = torch.linalg.eigvalsh(m).clamp_min(0)
    return torch.diagonal(sigma).sum() + torch.diagonal(sigma_ref).sum() - 2.0 * evals.sqrt().sum()


def frechet_distance(
    mu: torch.Tensor,
    sigma: torch.Tensor,
    mu_ref: torch.Tensor,
    sigma_ref: torch.Tensor,
    sigma_ref_sqrt: torch.Tensor,
) -> torch.Tensor:
    diff = mu - mu_ref
    return diff.dot(diff) + trace_term(sigma, sigma_ref, sigma_ref_sqrt)


@dataclass
class MomentEMA:
    """Running feature moments, differentiable only through the current batch."""

    dim: int
    beta: float = 0.999
    device: torch.device = torch.device("cpu")
    mu: Optional[torch.Tensor] = None
    m2: Optional[torch.Tensor] = None
    count: int = 0

    def __post_init__(self) -> None:
        if self.mu is None:
            self.mu = torch.zeros(self.dim, dtype=torch.float64, device=self.device)
            self.m2 = torch.zeros(self.dim, self.dim, dtype=torch.float64, device=self.device)

    def warm_start(self, feats: torch.Tensor) -> None:
        """Seed running moments with a no-grad batch of features."""
        x = gather_features(feats.detach()).double().to(self.mu.device)
        n = x.shape[0]
        total = self.count + n
        self.mu = (self.mu * self.count + x.sum(0)) / total
        self.m2 = (self.m2 * self.count + x.T @ x) / total
        self.count = total

    def stats(self, feats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = feats.double()
        mu = self.beta * self.mu.detach() + (1.0 - self.beta) * x.mean(0)
        m2 = self.beta * self.m2.detach() + (1.0 - self.beta) * (x.T @ x) / x.shape[0]
        return mu, m2 - mu.unsqueeze(1) * mu.unsqueeze(0)

    @torch.no_grad()
    def update(self, feats: torch.Tensor) -> None:
        x = feats.detach().double().to(self.mu.device)
        self.mu = self.beta * self.mu + (1.0 - self.beta) * x.mean(0)
        self.m2 = self.beta * self.m2 + (1.0 - self.beta) * (x.T @ x) / x.shape[0]
        self.count += x.shape[0]


SPACES = {
    "dinov2": "vit_small_patch14_dinov2.lvd142m",
    "inception": "inception_v3.tf_in1k",
}

LOCAL_SPACES = {
    "dinov2_b14": ("vit_base_patch14_dinov2.lvd142m", (224, 308), IMAGENET_MEAN, IMAGENET_STD),
    "clip_b16": ("vit_base_patch16_clip_224.openai", (224, 288), CLIP_MEAN, CLIP_STD),
}


def build_local_vit(
    space: str, weights: str, device: Optional[torch.device] = None
) -> Tuple[torch.nn.Module, int, Tuple[float, ...], Tuple[float, ...], Tuple[int, int]]:
    """Build a frozen ViT from a local checkpoint, returning pre-projection CLS features."""
    import timm
    from timm.layers import resample_abs_pos_embed
    from timm.models.vision_transformer import checkpoint_filter_fn

    if space not in LOCAL_SPACES:
        raise ValueError(f"unknown local space {space!r}; have {sorted(LOCAL_SPACES)}")
    arch, hw, mean, std = LOCAL_SPACES[space]
    model = timm.create_model(arch, pretrained=False, num_classes=0, img_size=hw)
    sd = checkpoint_filter_fn(dict(torch.load(weights, map_location="cpu")), model)
    if sd["pos_embed"].shape != model.pos_embed.shape:
        prefix = 0 if getattr(model, "no_embed_class", False) else model.num_prefix_tokens
        old = int(round((sd["pos_embed"].shape[1] - prefix) ** 0.5))
        sd["pos_embed"] = resample_abs_pos_embed(
            sd["pos_embed"], new_size=model.patch_embed.grid_size, old_size=(old, old), num_prefix_tokens=prefix
        )
    sd = {k: v for k, v in sd.items() if not k.startswith("head.")}
    model.load_state_dict(sd, strict=True)
    model = model.eval().requires_grad_(False)
    if device is not None:
        model = model.to(device)
    return model, int(model.num_features), mean, std, hw


def build_extractor(
    space: str,
    device: Optional[torch.device] = None,
    resolution: Optional[int] = None,
    weights: Optional[str] = None,
) -> Tuple[torch.nn.Module, int, Tuple[float, ...], Tuple[float, ...], int | Tuple[int, int]]:
    """Build a frozen perceptual feature extractor for ``space``."""
    import timm

    if space in LOCAL_SPACES:
        if not weights:
            raise ValueError(f"space {space!r} needs a local weights path")
        return build_local_vit(space, weights, device)
    if space not in SPACES:
        raise ValueError(f"unknown feature space {space!r}; have {sorted(SPACES | LOCAL_SPACES)}")
    kwargs = {}
    if space == "dinov2":
        kwargs["img_size"] = resolution or 224
    model = timm.create_model(SPACES[space], pretrained=True, num_classes=0, **kwargs)
    model = model.eval().requires_grad_(False)
    cfg = timm.data.resolve_data_config({}, model=model)
    size = int(kwargs.get("img_size") or cfg["input_size"][-1])
    if device is not None:
        model = model.to(device)
    return model, int(model.num_features), tuple(cfg["mean"]), tuple(cfg["std"]), size


def resolution_hw(resolution) -> Tuple[int, int]:
    if isinstance(resolution, int):
        return (resolution, resolution)
    return (int(resolution[0]), int(resolution[1]))


@dataclass
class FDJudge:
    """Frozen perceptual feature space, reference statistics, and running moments."""

    name: str
    extractor: torch.nn.Module
    dim: int
    mu_ref: torch.Tensor
    sigma_ref: torch.Tensor
    sigma_ref_sqrt: torch.Tensor
    ema: MomentEMA
    weight: float = 1.0
    resolution: int | Tuple[int, int] = 224
    mean: Tuple[float, ...] = IMAGENET_MEAN
    std: Tuple[float, ...] = IMAGENET_STD
    centred: bool = False

    @property
    def temporal(self) -> bool:
        return bool(getattr(self.extractor, "temporal", False))

    def features(self, frames01: torch.Tensor) -> torch.Tensor:
        """Extract features for ``(N, 3, H, W)`` frames in ``[0, 1]``."""
        device = self.mu_ref.device
        mean = torch.tensor(self.mean, device=device).view(1, 3, 1, 1)
        std = torch.tensor(self.std, device=device).view(1, 3, 1, 1)
        x = frames01.to(device)
        if self.resolution and tuple(x.shape[-2:]) != resolution_hw(self.resolution):
            hw = resolution_hw(self.resolution)
            x = F.interpolate(x.float(), size=hw, mode="bilinear", antialias=True)
        return self.extractor(((x - mean) / std).float())

    def scored_features(self, frames01: torch.Tensor, centre_on: Optional[torch.Tensor] = None) -> torch.Tensor:
        feats = self.features(frames01)
        if not self.centred:
            return feats
        if centre_on is None:
            raise ValueError(f"{self.name} reference is clip-centred; pass the ground-truth frames")
        if centre_on.shape[0] != frames01.shape[0]:
            raise ValueError(f"centre_on has {centre_on.shape[0]} frames, rollout {frames01.shape[0]}")
        with torch.no_grad():
            centre = self.features(centre_on).mean(0, keepdim=True)
        return feats - centre

    def loss(
        self, frames01: torch.Tensor, eps: float = 0.01, centre_on: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, float]:
        """Return scale-normalized Fréchet Distance and its raw detached value."""
        feats = gather_features(self.scored_features(frames01, centre_on))
        mu, sigma = self.ema.stats(feats)
        fd = frechet_distance(mu, sigma, self.mu_ref, self.sigma_ref, self.sigma_ref_sqrt)
        self.ema.update(feats)
        return world_size() * fd / (fd.detach() + eps), float(fd.detach())


def load_judge(
    stats_path: str,
    device: torch.device,
    *,
    beta: float = 0.999,
    weight: float = 1.0,
    weights: Optional[str] = None,
) -> FDJudge:
    """Build an ``FDJudge`` from reference statistics written by ``scripts/pixel_fd_ref_from_latents.py``."""
    ref = np.load(stats_path)
    space = str(ref["space"]) if "space" in ref else "dinov2"
    mu_ref = torch.from_numpy(ref["mu"]).double().to(device)
    sigma_ref = torch.from_numpy(ref["sigma"]).double().to(device)
    if weights is None and "weights" in ref:
        weights = str(ref["weights"])
        # stats record the path they were built with; fall back to the repo copy
        local = os.path.join("weights", os.path.basename(weights))
        if not os.path.exists(weights) and os.path.exists(local):
            weights = local
    extractor, dim, mean, std, resolution = build_extractor(space, device, weights=weights)
    if dim != int(mu_ref.shape[0]):
        raise ValueError(
            f"{stats_path} holds {mu_ref.shape[0]}-d statistics but {space} "
            f"produces {dim}-d features"
        )
    return FDJudge(
        name=space,
        extractor=extractor,
        dim=dim,
        mu_ref=mu_ref,
        sigma_ref=sigma_ref,
        sigma_ref_sqrt=psd_sqrt(sigma_ref),
        ema=MomentEMA(dim=dim, beta=beta, device=device),
        weight=weight,
        resolution=resolution,
        mean=mean,
        std=std,
        centred=bool(ref["centred"]) if "centred" in ref else False,
    )


def judge_frames(judge: FDJudge, frames01: torch.Tensor, frame_stride: int = 1) -> torch.Tensor:
    return frames01 if judge.temporal else frames01[:: int(frame_stride)]


def fd_loss(
    judges: Sequence[FDJudge],
    frames01: torch.Tensor,
    frame_stride: int = 1,
    centre_on: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Weighted sum of normalized perceptual Fréchet distances."""
    total = torch.zeros((), device=frames01.device)
    logs: Dict[str, float] = {}
    for judge in judges:
        gt = judge_frames(judge, centre_on, frame_stride) if judge.centred and centre_on is not None else None
        normalised, raw = judge.loss(judge_frames(judge, frames01, frame_stride), centre_on=gt)
        total = total + judge.weight * normalised.to(total.device)
        logs[f"fd_{judge.name}"] = raw
    return total, logs
