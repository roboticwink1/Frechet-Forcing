"""Memory-bounded differentiable decoding of rollout tails with the Wan2.1 VAE.

Decoding a few latents at 480x832 with gradients exceeds a shared GPU, so the causal decoder
is first warmed up on ``warm`` preceding latents without gradients (their frames are
discarded, as the leading chunk in MiniWorld), and only the last ``n`` latents are decoded
with gradients, under activation checkpointing. The warm cache is snapshotted, so the
recomputation in the backward pass starts from the same decoder state.
"""

from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint


def _normalise(vae, z: torch.Tensor) -> torch.Tensor:
    mean = vae.mean.to(z.device, z.dtype).view(1, -1, 1, 1, 1)
    std = vae.std.to(z.device, z.dtype).view(1, -1, 1, 1, 1)
    return z * std + mean


def _decode_steps(model, x: torch.Tensor):
    out = []
    for i in range(x.shape[2]):
        model._conv_idx = [0]
        out.append(model.decoder(x[:, :, i : i + 1], feat_cache=model._feat_map, feat_idx=model._conv_idx))
    return torch.cat(out, 2)


def decode_frames(vae, latents: torch.Tensor, *, warm: int = 2, n: int = 1, stride: int = 1) -> torch.Tensor:
    """Frames in [0, 1] ``(N, 3, H, W)`` of the last ``n`` latents of ``(B, T, C, h, w)`` latents."""
    model = vae.model
    frames = []
    for b in range(latents.shape[0]):
        z = _normalise(vae, latents[b : b + 1, -(warm + n) :].permute(0, 2, 1, 3, 4))  # (1, C, T, h, w)
        with torch.no_grad():
            model.clear_cache()
            _decode_steps(model, model.conv2(z[:, :, :warm]))
            snapshot = list(model._feat_map)

        def run(zg: torch.Tensor) -> torch.Tensor:
            model._feat_map = list(snapshot)
            return _decode_steps(model, model.conv2(zg))

        rgb = checkpoint(run, z[:, :, warm:], use_reentrant=False) if z.requires_grad else run(z[:, :, warm:])
        model.clear_cache()
        rgb = rgb[0].float().clamp(-1, 1).permute(1, 0, 2, 3)  # (T, 3, H, W)
        frames.append(((rgb + 1.0) * 0.5)[::stride])
    return torch.cat(frames, 0)
