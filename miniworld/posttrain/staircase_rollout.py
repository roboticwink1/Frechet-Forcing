"""AR-diffusion staircase rollout mirroring streaming inference, with truncated backprop."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import List, Optional, Sequence

import torch

from miniworld.posttrain.common import no_cond_dropout
from miniworld.posttrain.score_cache import (
    ScoreCacheState,
    append_clean_chunk,
    predict_with_cache,
    prefill_clean_cache,
)


def _recompute_safe_autocast():
    """Re-enter autocast with its weight cache disabled for non-reentrant checkpointing."""
    if not torch.is_autocast_enabled():
        return contextlib.nullcontext()
    try:
        dtype = torch.get_autocast_dtype("cuda")
    except (AttributeError, TypeError):
        dtype = torch.get_autocast_gpu_dtype()
    return torch.autocast("cuda", dtype=dtype, cache_enabled=False)


@dataclass
class StaircaseOutput:
    """Result of :func:`staircase_rollout`."""

    latents: torch.Tensor
    grad_slice: slice
    graded_chunks: List[int]
    chain_len: List[int]
    num_outer_steps: int
    effective_steps: int


def effective_ladder_steps(
    num_steps: int, total_chunks: int, inflight_chunks: int, ar_step: int
) -> int:
    """Clamp ladder steps to a chunk's maximum residence in the FIFO in-flight window."""
    if total_chunks <= inflight_chunks:
        return int(num_steps)
    return min(int(num_steps), int(inflight_chunks) * max(int(ar_step), 1))


def staircase_rollout(
    student,
    clean_latents: torch.Tensor,
    cond_seq: torch.Tensor,
    *,
    total_len: Optional[int] = None,
    history_len: int = 1,
    num_steps: int = 8,
    ar_step: int = 1,
    inflight_chunks: int = 8,
    max_cache_chunks: int = 24,
    sink_frames: int = 1,
    grad_outer_steps: int = 0,
    noise: Optional[torch.Tensor] = None,
    rung_values: Optional[Sequence[float]] = None,
    anchor_latents: Optional[torch.Tensor] = None,
) -> StaircaseOutput:
    """Roll the student out through the AR-diffusion staircase.

    With ``grad_outer_steps=0``, this is numerically identical to
    ``DiffusionForcingDenoiser.generate_eval_latents_streaming`` at ``cfg_scale=1``.
    With ``grad_outer_steps>0``, the trailing ``grad_outer_steps`` outer Euler steps
    stay in the autograd graph while KV-cache commits remain detached.
    """
    if anchor_latents is not None and rung_values is None:
        raise ValueError("anchor_latents needs rung_values; entering at t=1 anchors nothing")
    ctx = _recompute_safe_autocast() if grad_outer_steps > 0 else contextlib.nullcontext()
    with ctx, no_cond_dropout(student):
        return _staircase_rollout_impl(
            student,
            clean_latents,
            cond_seq,
            total_len=total_len,
            history_len=history_len,
            num_steps=num_steps,
            ar_step=ar_step,
            inflight_chunks=inflight_chunks,
            max_cache_chunks=max_cache_chunks,
            sink_frames=sink_frames,
            grad_outer_steps=grad_outer_steps,
            noise=noise,
            rung_values=rung_values,
            anchor_latents=anchor_latents,
        )


def _staircase_rollout_impl(
    student,
    clean_latents: torch.Tensor,
    cond_seq: torch.Tensor,
    *,
    total_len: Optional[int],
    history_len: int,
    num_steps: int,
    ar_step: int,
    inflight_chunks: int,
    max_cache_chunks: int,
    sink_frames: int,
    grad_outer_steps: int,
    noise: Optional[torch.Tensor],
    rung_values: Optional[Sequence[float]] = None,
    anchor_latents: Optional[torch.Tensor] = None,
) -> StaircaseOutput:
    b, c, t_full, h, w = clean_latents.shape
    device, dtype = clean_latents.device, clean_latents.dtype
    chunk_size = int(student.df_chunk_size)

    total_len = int(total_len or t_full)
    total_len = min(total_len, t_full, cond_seq.shape[1])
    ctx_len = int(history_len)
    assert ctx_len > 0, f"history_len must be > 0, got {ctx_len}"

    active_frames = (int(max_cache_chunks) + int(inflight_chunks)) * chunk_size
    rope_frames = int(getattr(student, "trained_num_frames", 0)) or student.cfg.latent_frames
    assert active_frames <= rope_frames, (
        f"[Staircase] active window (cache={max_cache_chunks} + "
        f"inflight={inflight_chunks}) = {active_frames} frames exceeds "
        f"trained_num_frames={rope_frames}. Reduce --stream_max_cache_chunks "
        f"or --stream_inflight_chunks."
    )

    if noise is None:
        z_full = torch.randn(b, c, total_len, h, w, device=device, dtype=dtype)
    else:
        z_full = noise[:, :, :total_len].to(device=device, dtype=dtype).clone()
    if anchor_latents is not None:
        t_entry = float(rung_values[0])
        z_full = (1.0 - t_entry) * anchor_latents[:, :, :total_len] + t_entry * z_full
    z_full[:, :, :ctx_len] = clean_latents[:, :, :ctx_len]

    total_chunks = (total_len + chunk_size - 1) // chunk_size
    chunk_slices = [
        slice(i * chunk_size, min((i + 1) * chunk_size, total_len)) for i in range(total_chunks)
    ]
    z_chunks: List[torch.Tensor] = [z_full[:, :, sl].clone() for sl in chunk_slices]

    n_full_ctx_chunks = ctx_len // chunk_size
    n_full_ctx_frames = n_full_ctx_chunks * chunk_size

    effective_steps = effective_ladder_steps(
        num_steps, total_chunks, inflight_chunks, ar_step
    )
    prev_ar = student.df_ardiff_step
    student.df_ardiff_step = int(ar_step)
    try:
        t_sched, t_next_sched, update_mask = student._build_chunk_sampling_schedule(
            total_chunks=total_chunks,
            device=device,
            dtype=dtype,
            n_context_chunks=n_full_ctx_chunks,
            effective_steps=effective_steps,
            rung_values=rung_values,
        )
        valid_intervals = student._compute_fifo_valid_intervals(
            update_mask, total_chunks, max_chunks_in_window=inflight_chunks
        )
    finally:
        student.df_ardiff_step = prev_ar

    max_cache_frames = int(max_cache_chunks) * chunk_size
    if n_full_ctx_frames > 0:
        state = prefill_clean_cache(
            student,
            z_full[:, :, :n_full_ctx_frames],
            cond_seq[:, :n_full_ctx_frames],
            max_cache_frames=max_cache_frames,
            sink_frames=sink_frames,
        )
    else:
        state = ScoreCacheState.empty(student.net.depth)
        state.max_cache_frames = max_cache_frames
        state.sink_frames = int(sink_frames)

    num_outer_steps = int(t_sched.shape[0])
    grad_start = (
        num_outer_steps - int(grad_outer_steps) if grad_outer_steps > 0 else num_outer_steps
    )
    last_win_sc = n_full_ctx_chunks
    chain_len = [0] * total_chunks

    def _pin_context() -> None:
        for ci in range(total_chunks):
            sl = chunk_slices[ci]
            if sl.start >= ctx_len:
                break
            n_pin = min(sl.stop, ctx_len) - sl.start
            z_chunks[ci] = torch.cat(
                [clean_latents[:, :, sl.start : sl.start + n_pin], z_chunks[ci][:, :, n_pin:]],
                dim=2,
            )

    for step in range(num_outer_steps):
        win_sc, win_ec = valid_intervals[step]
        win_sc = max(win_sc, n_full_ctx_chunks)

        while last_win_sc < win_sc:
            ci = last_win_sc
            state = append_clean_chunk(
                student,
                state,
                z_chunks[ci].detach(),
                cond_seq[:, chunk_slices[ci]],
                enable_grad=False,
            )
            last_win_sc += 1

        if win_ec <= win_sc:
            continue

        enable_grad = step >= grad_start
        win_sf = win_sc * chunk_size
        win_ef = min(win_ec * chunk_size, total_len)
        local_slices = [
            slice(chunk_slices[ci].start - win_sf, chunk_slices[ci].stop - win_sf)
            for ci in range(win_sc, win_ec)
        ]
        inflight_z = torch.cat([z_chunks[ci] for ci in range(win_sc, win_ec)], dim=2)
        inflight_cond = cond_seq[:, win_sf:win_ef]

        n_local = win_ef - win_sf
        t_frame = student._broadcast_chunk_values_to_frames(
            t_sched[step, win_sc:win_ec].unsqueeze(0).expand(b, -1), local_slices, n_local
        )
        t_next_frame = student._broadcast_chunk_values_to_frames(
            t_next_sched[step, win_sc:win_ec].unsqueeze(0).expand(b, -1), local_slices, n_local
        )

        ctx_in_inflight = min(max(0, ctx_len - win_sf), n_local)
        if ctx_in_inflight > 0:
            t_frame = t_frame.clone()
            t_next_frame = t_next_frame.clone()
            t_frame[:, :ctx_in_inflight] = 0.0
            t_next_frame[:, :ctx_in_inflight] = 0.0
            inflight_z = torch.cat(
                [
                    clean_latents[:, :, win_sf : win_sf + ctx_in_inflight],
                    inflight_z[:, :, ctx_in_inflight:],
                ],
                dim=2,
            )

        v = predict_with_cache(
            student, state, inflight_z, t_frame, inflight_cond, enable_grad=enable_grad
        )

        row = update_mask[step, win_sc:win_ec]
        for lci, ci in enumerate(range(win_sc, win_ec)):
            if not bool(row[lci]):
                continue
            sl = local_slices[lci]
            dt = (t_next_frame[:, sl] - t_frame[:, sl]).view(b, 1, -1, 1, 1)
            z_chunks[ci] = z_chunks[ci] - dt * v[:, :, sl]
            if enable_grad:
                chain_len[ci] += 1

        _pin_context()

    graded = [ci for ci in range(total_chunks) if chain_len[ci] > 0]
    if graded:
        grad_slice = slice(chunk_slices[graded[0]].start, chunk_slices[graded[-1]].stop)
    else:
        grad_slice = slice(total_len, total_len)

    return StaircaseOutput(
        latents=torch.cat(z_chunks, dim=2),
        grad_slice=grad_slice,
        graded_chunks=graded,
        chain_len=[chain_len[ci] for ci in graded],
        num_outer_steps=num_outer_steps,
        effective_steps=effective_steps,
    )
