"""Reference-free visual quality probe via DINOv2 Fréchet distance."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from miniworld.eval.fvd import frechet_distance
from miniworld.vae.codec import StreamingVAEDecoder

DEFAULT_DINO_MODEL = "vit_small_patch14_dinov2.lvd142m"
DINO_INPUT_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class ManifoldReference:
    """Real-frame Gaussian in DINOv2 space and its finite-sample floor."""

    mu: np.ndarray
    sigma: np.ndarray
    floor: float
    num_frames: int


def load_dinov2(
    model_name: str = DEFAULT_DINO_MODEL,
    device: Optional[torch.device] = None,
) -> nn.Module:
    import timm

    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(
        model_name, pretrained=True, num_classes=0, img_size=DINO_INPUT_SIZE
    )
    model = model.to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.no_grad()
def extract_dino_features(
    dino: nn.Module,
    frames_01: torch.Tensor,
    *,
    batch_size: int = 32,
) -> np.ndarray:
    """Compute DINOv2 CLS features for ``(N, 3, H, W)`` frames in ``[0, 1]``."""
    assert frames_01.ndim == 4 and frames_01.shape[1] == 3, f"bad shape {tuple(frames_01.shape)}"
    dev = next(dino.parameters()).device
    mean = torch.tensor(IMAGENET_MEAN, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    out: List[np.ndarray] = []
    for s in range(0, frames_01.shape[0], batch_size):
        sub = frames_01[s : s + batch_size].to(dev, dtype=torch.float32).clamp(0.0, 1.0)
        resized = F.interpolate(
            sub, size=(DINO_INPUT_SIZE, DINO_INPUT_SIZE), mode="bilinear", align_corners=False
        )
        feats = dino((resized - mean) / std)
        out.append(feats.detach().float().cpu().numpy())
    return np.concatenate(out, axis=0)


def fit_gaussian(feats: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    feats64 = feats.astype(np.float64)
    return feats64.mean(axis=0), np.cov(feats64, rowvar=False)


def split_half_floor(feats: np.ndarray, seed: int = 0) -> float:
    """Fréchet distance between two halves of ``feats`` (finite-sample noise floor)."""
    n = feats.shape[0]
    if n < 4:
        return float("nan")
    perm = np.random.default_rng(seed).permutation(n)
    half = n // 2
    mu_a, sig_a = fit_gaussian(feats[perm[:half]])
    mu_b, sig_b = fit_gaussian(feats[perm[half : 2 * half]])
    return frechet_distance(mu_a, sig_a, mu_b, sig_b)


@torch.no_grad()
def decode_latents_to_01(
    vae,
    latents: torch.Tensor,
    *,
    chunk: int = 2,
    frame_stride: int = 1,
) -> torch.Tensor:
    """Stream-decode ``(1, C, T_lat, H, W)`` latents to ``(N, 3, H_rgb, W_rgb)`` in ``[0, 1]``."""
    dec = StreamingVAEDecoder(vae)
    dec.begin()
    kept: List[torch.Tensor] = []
    seen = 0
    stride = max(int(frame_stride), 1)
    try:
        for s in range(0, latents.shape[2], chunk):
            rgb = dec.step(latents[:1, :, s : s + chunk].float())
            frames = ((rgb[0].float().clamp(-1.0, 1.0) + 1.0) * 0.5).permute(1, 0, 2, 3)
            for idx in range(frames.shape[0]):
                if seen % stride == 0:
                    kept.append(frames[idx].cpu())
                seen += 1
    finally:
        dec.end()
    return torch.stack(kept, dim=0)


@dataclass
class ManifoldProbe:
    """Hold DINOv2 and real-frame reference statistics to score rollout segments."""

    dino: nn.Module
    decode_chunk: int = 2
    frame_stride: int = 4
    reference: Optional[ManifoldReference] = field(default=None)

    @classmethod
    def build(
        cls,
        device: torch.device,
        *,
        decode_chunk: int = 2,
        frame_stride: int = 4,
        _segments: int = 3,
    ) -> "ManifoldProbe":
        return cls(
            dino=load_dinov2(device=device),
            decode_chunk=decode_chunk,
            frame_stride=frame_stride,
        )

    def embed_latents(self, vae, latents: torch.Tensor) -> np.ndarray:
        frames = decode_latents_to_01(
            vae, latents, chunk=self.decode_chunk, frame_stride=self.frame_stride
        )
        return extract_dino_features(self.dino, frames)

    def fit_reference(self, vae, real_Clips: Sequence[torch.Tensor]) -> float:
        """Fit the reference Gaussian from a list of real latent clips."""
        feats = np.concatenate([self.embed_latents(vae, c) for c in real_Clips], axis=0)
        mu, sigma = fit_gaussian(feats)
        floor = split_half_floor(feats)
        self.reference = ManifoldReference(
            mu=mu, sigma=sigma, floor=floor, num_frames=int(feats.shape[0])
        )
        return floor

    def score_segments(
        self,
        vae,
        rolled_latents: torch.Tensor,
        *,
        segment_names: Sequence[str] = ("head", "mid", "tail"),
    ) -> Dict[str, float]:
        """Decode ``rolled_latents`` and return per-segment Fréchet distance to the reference."""
        assert self.reference is not None, "call fit_reference before score_segments"
        feats = self.embed_latents(vae, rolled_latents)
        k = len(segment_names)
        edges = np.linspace(0, feats.shape[0], k + 1, dtype=int)
        out: Dict[str, float] = {"frechet_floor": float(self.reference.floor)}
        for idx, name in enumerate(segment_names):
            seg = feats[edges[idx] : edges[idx + 1]]
            if seg.shape[0] < 2:
                out[f"frechet_{name}"] = float("nan")
                continue
            mu, sig = fit_gaussian(seg)
            out[f"frechet_{name}"] = frechet_distance(
                mu, sig, self.reference.mu, self.reference.sigma
            )
        mu_all, sig_all = fit_gaussian(feats)
        out["frechet_all"] = frechet_distance(
            mu_all, sig_all, self.reference.mu, self.reference.sigma
        )
        return out
