"""Generative Anchoring flow-matching loss on self-generated history."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

from miniworld.posttrain.common import without_cond_dropout
from miniworld.posttrain.score_cache import (
    ScoreCacheState,
    predict_with_cache,
    prefill_clean_cache,
)
from miniworld.posttrain.staircase_rollout import staircase_rollout

HISTORY_MODES = ("free", "anchored", "gt")
ANCHOR_GRIDS = ("ladder",)
ANCHOR_ROLLOUTS = ("staircase",)


@dataclass
class SelfRollConfig:
    """Configuration for Generative Anchoring (``selfroll_loss``)."""

    self_chunks: int = 8
    sup_chunks: int = 4
    history_len: int = 1
    num_steps: int = 8
    ar_step: int = 1
    inflight_chunks: int = 8
    max_cache_chunks: int = 24
    sink_frames: int = 1
    history_mode: str = "anchored"
    anchor_t: float = 0.7
    anchor_steps: int = 4
    anchor_grid: str = "ladder"
    anchor_rollout: str = "staircase"
    anchor_every: int = 4
    gt_adjacent_chunks: int = 0

    def __post_init__(self) -> None:
        if self.history_mode not in HISTORY_MODES:
            raise ValueError(f"history_mode must be one of {HISTORY_MODES}, got {self.history_mode!r}")
        if not 0.0 < float(self.anchor_t) <= 1.0:
            raise ValueError(f"anchor_t must be in (0, 1], got {self.anchor_t}")
        if int(self.anchor_steps) < 1:
            raise ValueError(f"anchor_steps must be >= 1, got {self.anchor_steps}")
        if self.anchor_grid not in ANCHOR_GRIDS:
            raise ValueError(f"anchor_grid must be one of {ANCHOR_GRIDS}, got {self.anchor_grid!r}")
        if self.anchor_rollout not in ANCHOR_ROLLOUTS:
            raise ValueError(
                f"anchor_rollout must be one of {ANCHOR_ROLLOUTS}, got {self.anchor_rollout!r}"
            )
        if int(self.gt_adjacent_chunks) < 0:
            raise ValueError(f"gt_adjacent_chunks must be >= 0, got {self.gt_adjacent_chunks}")


def _window_timesteps(
    student, b: int, n_frames: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Sample chunk-wise non-decreasing Rectified Flow timesteps for the supervised window."""
    slices = student._build_chunk_slices(n_frames)
    scale = float(max(student.df_train_time_bins - 1, 1))
    chunk_t = torch.zeros(b, len(slices), device=device, dtype=dtype)
    for i in range(b):
        seq = student._sample_df_chunk_timesteps(len(slices), device=device)
        chunk_t[i] = seq.to(dtype=dtype) / scale
    chunk_t = student.logit_normal_warp(chunk_t)
    chunk_t = student.shift_timestep(chunk_t, student.timestep_shift)
    return student._broadcast_chunk_values_to_frames(chunk_t, slices, n_frames)


def anchor_grid(student, cfg: SelfRollConfig) -> list:
    """Return the suffix of the student's shifted sampling ladder starting nearest ``cfg.anchor_t``."""
    ts = torch.linspace(1.0, 0.0, int(cfg.num_steps) + 1)
    ts = student.shift_timestep(ts, float(student.timestep_shift))
    start = int((ts - float(cfg.anchor_t)).abs().argmin())
    grid = [float(x) for x in ts[start:].tolist()]
    if len(grid) < 2:
        raise ValueError(
            f"anchor_t={cfg.anchor_t} lands on the last rung of a {cfg.num_steps}-step "
            "ladder, leaving nothing to descend; lower it or raise num_steps"
        )
    grid[-1] = 0.0
    return grid


@torch.no_grad()
def anchored_history(
    student,
    latents: torch.Tensor,
    cond_seq: torch.Tensor,
    ctx_frames: int,
    cfg: SelfRollConfig,
) -> Tuple[torch.Tensor, Optional[ScoreCacheState]]:
    """Build partially denoised history via the staircase sampler anchored at ``anchor_t``."""
    rungs = anchor_grid(student, cfg)
    out = staircase_rollout(
        student,
        latents,
        cond_seq,
        total_len=ctx_frames,
        history_len=int(cfg.history_len),
        num_steps=len(rungs) - 1,
        ar_step=int(cfg.ar_step),
        inflight_chunks=int(cfg.inflight_chunks),
        max_cache_chunks=int(cfg.max_cache_chunks),
        sink_frames=int(cfg.sink_frames),
        grad_outer_steps=0,
        rung_values=rungs,
        anchor_latents=latents,
    )
    return out.latents[:, :, :ctx_frames], None


def context_drift(
    context: torch.Tensor,
    gt: torch.Tensor,
    chunk: int,
    frame_mask: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Compute drift summary statistics comparing ``context`` against ``gt``."""
    with torch.no_grad():
        if frame_mask is not None:
            if frame_mask.shape[0] != context.shape[2]:
                raise ValueError(
                    f"frame_mask covers {frame_mask.shape[0]} frames, history has "
                    f"{context.shape[2]}"
                )
            context = context[:, :, frame_mask]
            gt = gt[:, :, frame_mask]
        gap = _relative_gap(context, gt)
        tail = _relative_gap(context[:, :, -chunk:], gt[:, :, -chunk:])
        ratio = context.std(dim=(1, 3, 4)).mean() / gt.std(dim=(1, 3, 4)).mean().clamp_min(1e-6)
        hf = _hf_energy(context).mean() / _hf_energy(gt).mean().clamp_min(1e-6)
        hf_tail = _hf_energy(context[:, :, -chunk:]).mean() / _hf_energy(
            gt[:, :, -chunk:]
        ).mean().clamp_min(1e-6)
    return {
        "ctx_gap": float(gap),
        "ctx_gap_tail": float(tail),
        "ctx_std_ratio": float(ratio),
        "ctx_hf_ratio": float(hf),
        "ctx_hf_ratio_tail": float(hf_tail),
    }


def _hf_energy(z: torch.Tensor) -> torch.Tensor:
    """Per-frame spatial gradient energy, ``(B, T)``."""
    f = z.float()
    dx = (f[:, :, :, :, 1:] - f[:, :, :, :, :-1]).abs().mean(dim=(1, 3, 4))
    dy = (f[:, :, :, 1:, :] - f[:, :, :, :-1, :]).abs().mean(dim=(1, 3, 4))
    return (dx + dy) * 0.5


def _relative_gap(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    num = (a.float() - b.float()).flatten(1).norm(dim=1)
    den = b.float().flatten(1).norm(dim=1).clamp_min(1e-6)
    return (num / den).mean()


@without_cond_dropout
def selfroll_loss(
    student,
    latents: torch.Tensor,
    cond_seq: torch.Tensor,
    cfg: SelfRollConfig,
    *,
    noise: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Flow-matching loss on ``sup_chunks`` conditioned on self-generated history."""
    chunk = int(student.df_chunk_size)
    ctx_frames = int(cfg.self_chunks) * chunk
    sup_frames = int(cfg.sup_chunks) * chunk
    b, _, total, _, _ = latents.shape

    if ctx_frames < chunk:
        raise ValueError(f"need at least one context chunk, got self_chunks={cfg.self_chunks}")
    if sup_frames < chunk:
        raise ValueError(f"need at least one supervised chunk, got sup_chunks={cfg.sup_chunks}")
    if ctx_frames + sup_frames > total:
        raise ValueError(
            f"context {ctx_frames} + window {sup_frames} exceeds clip {total}; "
            "lower --self_chunks/--sup_chunks or raise --latent_frames"
        )

    gt_ctx = latents[:, :, :ctx_frames]
    state = None
    if cfg.history_mode == "gt":
        context = gt_ctx
    elif cfg.history_mode == "anchored":
        context, state = anchored_history(student, latents, cond_seq, ctx_frames, cfg)
        context = context.detach()
    else:
        with torch.no_grad():
            out = staircase_rollout(
                student,
                latents,
                cond_seq,
                total_len=ctx_frames,
                history_len=int(cfg.history_len),
                num_steps=int(cfg.num_steps),
                ar_step=int(cfg.ar_step),
                inflight_chunks=int(cfg.inflight_chunks),
                max_cache_chunks=int(cfg.max_cache_chunks),
                sink_frames=int(cfg.sink_frames),
                grad_outer_steps=0,
                noise=noise,
            )
        context = out.latents[:, :, :ctx_frames].detach()

    gt_tail = min(int(cfg.gt_adjacent_chunks) * chunk, ctx_frames)
    if gt_tail > 0 and cfg.history_mode != "gt":
        context = torch.cat(
            [context[:, :, : ctx_frames - gt_tail], gt_ctx[:, :, ctx_frames - gt_tail :]], dim=2
        )
        state = None

    if state is None:
        state = prefill_clean_cache(
            student,
            context,
            cond_seq[:, :ctx_frames],
            max_cache_frames=int(cfg.max_cache_chunks) * chunk,
            sink_frames=int(cfg.sink_frames),
            enable_grad=False,
        )

    win = latents[:, :, ctx_frames : ctx_frames + sup_frames]
    cond_win = cond_seq[:, ctx_frames : ctx_frames + sup_frames]
    t_frame = _window_timesteps(student, b, sup_frames, win.device, win.dtype)
    eps = torch.randn_like(win)
    t_view = t_frame.view(b, 1, sup_frames, 1, 1)
    z = (1.0 - t_view) * win + t_view * eps
    v_target = win - eps

    v_pred = predict_with_cache(
        student, state, z, t_frame, cond_win, enable_grad=True
    )
    loss = ((v_target - v_pred) ** 2).mean(dim=(1, 3, 4)).mean()

    stats: Dict[str, float] = {
        "loss": float(loss.detach()),
        "ctx_frames": float(ctx_frames),
        "sup_frames": float(sup_frames),
        "cache_frames": float(state.cache_frames),
        "t_mean": float(t_frame.mean()),
    }
    frame_mask = torch.ones(ctx_frames, dtype=torch.bool)
    frame_mask[ctx_frames - gt_tail :] = False
    stats["gt_adjacent_frames"] = float(gt_tail)
    if bool(frame_mask.any()):
        stats.update(context_drift(context, gt_ctx, chunk, frame_mask=frame_mask.to(latents.device)))
    return loss, stats
