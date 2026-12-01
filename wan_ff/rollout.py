"""The deployed block-causal few-step sampler of Self Forcing / LongLive, made trainable.

``WanStream`` mirrors ``pipeline/causal_inference.py`` of LongLive (local attention window,
attention sink, relative RoPE, KV-cache recommit at t=0) and adds what Fréchet Forcing needs:

* ``rollout``: a free rollout from real context blocks in which only the final denoising step
  of the last ``grad_blocks`` blocks stays in the autograd graph. Committed cache entries are
  always detached, so gradients never flow through the history.
* ``anchored_history`` + ``anchor_loss``: generative anchoring. A real history is noised to
  ``t_a`` and re-rendered by the sampler without gradients, its final block is replaced by the
  clean real block, and the denoising loss is applied to the following real blocks.

All latents are ``(B, T, C, H, W)`` as in the Wan wrappers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import torch

from wan_ff import FRAME_TOKENS, FRAMES_PER_BLOCK


@dataclass
class StreamConfig:
    denoising_steps: Sequence[int] = (1000, 750, 500, 250)
    local_attn_size: int = 12
    sink_size: int = 3
    context_noise: int = 0


class WanStream:
    def __init__(self, generator, cfg: StreamConfig, num_blocks: int = 30):
        self.generator = generator
        self.cfg = cfg
        self.scheduler = generator.get_scheduler()
        # warp_denoising_step=True, as in every released Self Forcing / LongLive config
        timesteps = torch.cat((self.scheduler.timesteps.cpu(), torch.tensor([0], dtype=torch.float32)))
        self.steps = timesteps[1000 - torch.tensor(list(cfg.denoising_steps), dtype=torch.long)]
        self.num_blocks = num_blocks
        self.kv = None
        self.xattn = None

    # ------------------------------------------------------------------ cache
    def reset(self, batch: int, dtype, device) -> None:
        size = self.cfg.local_attn_size * FRAME_TOKENS
        self.kv = [
            {
                "k": torch.zeros([batch, size, 12, 128], dtype=dtype, device=device),
                "v": torch.zeros([batch, size, 12, 128], dtype=dtype, device=device),
                "global_end_index": torch.tensor([0], dtype=torch.long, device=device),
                "local_end_index": torch.tensor([0], dtype=torch.long, device=device),
            }
            for _ in range(self.num_blocks)
        ]
        self.xattn = [
            {
                "k": torch.zeros([batch, 512, 12, 128], dtype=dtype, device=device),
                "v": torch.zeros([batch, 512, 12, 128], dtype=dtype, device=device),
                "is_init": False,
            }
            for _ in range(self.num_blocks)
        ]
        model = self.generator.model
        model.local_attn_size = self.cfg.local_attn_size
        model.num_frame_per_block = FRAMES_PER_BLOCK
        for module in model.modules():
            if hasattr(module, "max_attention_size"):
                module.max_attention_size = self.cfg.local_attn_size * FRAME_TOKENS
            if hasattr(module, "local_attn_size"):
                module.local_attn_size = self.cfg.local_attn_size

    def _call(self, x, cond, t: int, start_frame: int):
        b, f = x.shape[:2]
        timestep = torch.full([b, f], int(t), device=x.device, dtype=torch.int64)
        return self.generator(
            noisy_image_or_video=x,
            conditional_dict=cond,
            timestep=timestep,
            kv_cache=self.kv,
            crossattn_cache=self.xattn,
            current_start=start_frame * FRAME_TOKENS,
        )[1]

    @torch.no_grad()
    def commit(self, block: torch.Tensor, cond, start_frame: int) -> None:
        """Write a finished block into the KV cache at the context noise level."""
        if self.cfg.context_noise:
            block = self._add_noise(block, self.cfg.context_noise)
        self._call(block, cond, self.cfg.context_noise, start_frame)

    def _add_noise(self, x0: torch.Tensor, t) -> torch.Tensor:
        b, f = x0.shape[:2]
        tt = torch.full([b * f], int(t), device=x0.device, dtype=torch.long)
        return self.scheduler.add_noise(x0.flatten(0, 1), torch.randn_like(x0.flatten(0, 1)), tt).unflatten(0, (b, f))

    # ------------------------------------------------------------------ sampling
    def denoise_block(self, noisy, cond, start_frame: int, *, first_step: int = 0, grad: bool = False):
        """Run the few-step ladder from ``first_step``; only the last call may carry gradients."""
        x = noisy
        n = len(self.steps)
        for i in range(first_step, n):
            last = i == n - 1
            with torch.set_grad_enabled(grad and last):
                x0 = self._call(x, cond, self.steps[i], start_frame)
            if not last:
                x = self._add_noise(x0.detach(), self.steps[i + 1])
        return x0

    def rollout(
        self,
        context: torch.Tensor,
        noise: torch.Tensor,
        cond,
        *,
        grad_blocks: int = 0,
    ) -> torch.Tensor:
        """Generate ``noise.shape[1]`` latents after the real ``context`` (a whole number of blocks)."""
        b = context.shape[0]
        self.reset(b, context.dtype, context.device)
        start = 0
        for i in range(0, context.shape[1], FRAMES_PER_BLOCK):
            self.commit(context[:, i : i + FRAMES_PER_BLOCK], cond, start)
            start += FRAMES_PER_BLOCK
        n_blocks = noise.shape[1] // FRAMES_PER_BLOCK
        out: List[torch.Tensor] = []
        for j in range(n_blocks):
            grad = j >= n_blocks - grad_blocks
            x0 = self.denoise_block(noise[:, j * FRAMES_PER_BLOCK : (j + 1) * FRAMES_PER_BLOCK], cond, start, grad=grad)
            out.append(x0 if grad else x0.detach())
            self.commit(x0.detach(), cond, start)
            start += FRAMES_PER_BLOCK
        return torch.cat(out, dim=1)

    # ------------------------------------------------------------------ anchoring
    def anchor_step_index(self, anchor_t: float) -> int:
        """Index of the ladder rung closest to ``anchor_t`` (in [0, 1], 1 = pure noise)."""
        t = self.steps.float() / 1000.0
        return int((t - float(anchor_t)).abs().argmin())

    @torch.no_grad()
    def anchored_history(self, real: torch.Tensor, cond, n_blocks: int, anchor_t: float, end_on_real: bool = True) -> int:
        """Re-render the first ``n_blocks`` real blocks from noise level ``anchor_t``; return the next frame."""
        b = real.shape[0]
        self.reset(b, real.dtype, real.device)
        k = self.anchor_step_index(anchor_t)
        start = 0
        for j in range(n_blocks):
            block = real[:, start : start + FRAMES_PER_BLOCK]
            if not (end_on_real and j == n_blocks - 1):
                block = self.denoise_block(self._add_noise(block, self.steps[k]), cond, start, first_step=k)
            self.commit(block, cond, start)
            start += FRAMES_PER_BLOCK
        return start

    def anchor_loss(self, real: torch.Tensor, cond, start: int, window_blocks: int,
                    rungs: Optional[Sequence[int]] = None) -> torch.Tensor:
        """Denoising loss on ``window_blocks`` real blocks after the history in the cache, at a
        ladder rung drawn from ``rungs`` (all rungs by default)."""
        rungs = list(rungs) if rungs else list(range(len(self.steps)))
        losses = []
        for j in range(window_blocks):
            s = start + j * FRAMES_PER_BLOCK
            target = real[:, s : s + FRAMES_PER_BLOCK]
            idx = rungs[int(torch.randint(0, len(rungs), (1,)).item())]
            noisy = self._add_noise(target, self.steps[idx])
            x0 = self._call(noisy, cond, self.steps[idx], s)
            losses.append(torch.mean((x0.float() - target.float()) ** 2))
            self.commit(target, cond, s)
        return torch.stack(losses).mean()
