"""Differentiable Ctrl-World calls for training: the deployed EDM Euler sampler and its denoising loss.

``CtrlWorldSampler.denoise`` reproduces ``CtrlWorldDiffusionPipeline.__call__`` (guidance 1, no
mask or wrist conditioning) on batched tensors: SVD's Karras sigmas, v-prediction, Euler steps,
the 6 clean history latents prepended to the noisy frames and the current frame concatenated on
the channels. Only the last step may carry gradients; at sigma -> 0 the Euler update returns the
model's x0 estimate, so the output is one differentiable network call (as in MiniWorld / Wan).

``edm_loss`` is Ctrl-World's training objective (``CrtlWorld.forward``): log-normal sigma
(P_mean 0.7, P_std 1.6), x0 MSE weighted by (sigma^2 + 1) / sigma^2 on the predicted frames, the
history noised by up to ~0.3 and the current frame by up to 0.2.
"""

from __future__ import annotations

import copy
from typing import Optional

import einops
import torch

from ctrlworld_ff import NUM_FRAMES, NUM_HISTORY


def anchor_sigma(t: float) -> float:
    """EDM sigma with the signal-to-noise ratio of rectified-flow time ``t`` (x_t = (1-t) x + t eps)."""
    return float(t) / max(1.0 - float(t), 1e-6)


class CtrlWorldSampler:
    def __init__(self, model, noise_aug_strength: float = 0.02):
        self.model = model
        self.args = model.args
        self.scheduler = copy.deepcopy(model.pipeline.scheduler)
        self.scaling = float(model.vae.config.scaling_factor)
        self.noise_aug_strength = noise_aug_strength  # the pipeline's default, used by the deployed sampler

    def token(self, states: torch.Tensor, texts) -> torch.Tensor:
        """Normalised states (B, 11, 7) and instructions -> conditioning tokens (B, 11, 1024)."""
        m = self.model
        return m.action_encoder(states, texts, m.tokenizer, m.text_encoder, frame_level_cond=True)

    def time_ids(self, b: int, dtype, device, noise_aug: Optional[float] = None) -> torch.Tensor:
        aug = self.noise_aug_strength if noise_aug is None else noise_aug
        ids = self.model.pipeline._get_add_time_ids(self.args.fps, self.args.motion_bucket_id, aug, dtype, b, 1, False)
        return ids.to(device)

    def sigmas(self, steps: int):
        self.scheduler.set_timesteps(int(steps), device=self.model.unet.device)
        return self.scheduler.sigmas.clone(), self.scheduler.timesteps.clone(), float(self.scheduler.init_noise_sigma)

    def _call(self, x, sigma, t, history, image, token, ids):
        """x0 estimate of the noisy frames ``x`` (B, 5, 4, 72, 40) at ``sigma``."""
        unet = self.model.unet
        inp = torch.cat([history, x / (sigma ** 2 + 1) ** 0.5], dim=1)
        inp = torch.cat([inp, image], dim=2).to(unet.dtype)
        v = unet(inp, t, encoder_hidden_states=token.to(unet.dtype), added_time_ids=ids, frame_level_cond=True).sample
        v = v[:, NUM_HISTORY:].float()
        return v * (-sigma / (sigma ** 2 + 1) ** 0.5) + x.float() / (sigma ** 2 + 1)

    def denoise(
        self,
        history: torch.Tensor,
        current: torch.Tensor,
        token: torch.Tensor,
        noise: torch.Tensor,
        steps: int = 50,
        *,
        start_sigma: Optional[float] = None,
        start: Optional[torch.Tensor] = None,
        grad: bool = False,
    ) -> torch.Tensor:
        """History (B, 6, 4, 72, 40), current frame (B, 4, 72, 40), tokens (B, 11, 1024) -> frames (B, 5, 4, 72, 40).

        From pure noise by default (``noise`` scaled by the scheduler's initial sigma); with
        ``start_sigma`` and ``start`` the sampler resumes at the first step whose sigma is at most
        ``start_sigma`` from ``start + start_sigma * noise`` (generative anchoring's re-rendering).
        """
        sigmas, timesteps, init = self.sigmas(steps)
        b = current.shape[0]
        image = einops.repeat(current / self.scaling, "b c h w -> b f c h w", f=NUM_HISTORY + NUM_FRAMES)
        ids = self.time_ids(b, token.dtype, current.device)
        first = 0
        if start_sigma is None:
            x = noise.float() * init
        else:
            first = int((sigmas[:-1] > start_sigma).sum())
            x = start.float() + float(sigmas[first]) * noise.float()
        n = len(timesteps)
        for i in range(first, n):
            last = i == n - 1
            sigma, sigma_next = float(sigmas[i]), float(sigmas[i + 1])
            with torch.set_grad_enabled(grad and last):
                x0 = self._call(x, sigma, timesteps[i], history, image, token, ids)
            if last:
                return x0  # sigma_next == 0: the Euler step lands on x0
            x = (x + (x - x0) / sigma * (sigma_next - sigma)).detach()
        raise AssertionError("unreachable")

    def edm_loss(self, latents: torch.Tensor, token: torch.Tensor) -> torch.Tensor:
        """Ctrl-World's denoising loss; ``latents`` (B, 11, 4, 72, 40) are 6 history frames then the current and next 4."""
        dev = latents.device
        b = latents.shape[0]
        latents = latents.float()
        cur = latents[:, NUM_HISTORY]
        s_img = torch.rand([b, 1, 1, 1], device=dev) * 0.2
        cur = (cur + torch.randn_like(cur) * s_img) / (s_img ** 2 + 1) ** 0.5
        image = einops.repeat(cur, "b c h w -> b f c h w", f=latents.shape[1])
        sigma = (torch.randn([b, 1, 1, 1, 1], device=dev) * 1.6 + 0.7).exp()
        c_skip, c_out, c_in = 1 / (sigma ** 2 + 1), -sigma / (sigma ** 2 + 1) ** 0.5, 1 / (sigma ** 2 + 1) ** 0.5
        weight = (sigma ** 2 + 1) / sigma ** 2
        noisy = latents + torch.randn_like(latents) * sigma
        s_h = torch.randn([b, NUM_HISTORY, 1, 1, 1], device=dev) * 0.3
        hist = latents[:, :NUM_HISTORY]
        hist = (hist + s_h * torch.randn_like(hist)) / (s_h ** 2 + 1) ** 0.5
        inp = torch.cat([hist, c_in * noisy[:, NUM_HISTORY:]], dim=1)
        inp = torch.cat([inp, image / self.scaling], dim=2).to(self.model.unet.dtype)
        ids = self.time_ids(b, token.dtype, dev, noise_aug=0.0)
        pred = self.model.unet(inp, (sigma.log() / 4).reshape(b), encoder_hidden_states=token.to(self.model.unet.dtype),
                               added_time_ids=ids, frame_level_cond=True).sample.float()
        x0 = c_out * pred + c_skip * noisy
        return ((x0[:, NUM_HISTORY:] - latents[:, NUM_HISTORY:]) ** 2 * weight).mean()
