"""KV-cache management for causal AR-diffusion rollouts and anchoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch

from miniworld.denoiser import DiffusionForcingDenoiser


KVCache = List[Optional[Tuple[torch.Tensor, torch.Tensor]]]


@dataclass
class ScoreCacheState:
    """Rolling KV cache state for a causal AR-diffusion network."""

    cache: KVCache
    cache_frames: int = 0
    sink_frames: int = 0
    max_cache_frames: int = 48

    @staticmethod
    def empty(depth: int) -> "ScoreCacheState":
        return ScoreCacheState(cache=[None] * depth, cache_frames=0)


def empty_kv(depth: int) -> KVCache:
    return [None] * depth


@torch.no_grad()
def prefill_clean_cache(
    denoiser: DiffusionForcingDenoiser,
    clean_latents: torch.Tensor,
    cond_seq: torch.Tensor,
    *,
    max_cache_frames: Optional[int] = None,
    sink_frames: int = 1,
    enable_grad: bool = False,
) -> ScoreCacheState:
    """Prefill KV cache with chunk-aligned clean latents at ``t = 0``."""
    net = denoiser.net
    chunk_size = denoiser.df_chunk_size
    b, _, t_ctx, _, _ = clean_latents.shape
    device, dtype = clean_latents.device, clean_latents.dtype
    depth = net.depth
    state = ScoreCacheState.empty(depth)
    state.sink_frames = int(sink_frames)
    state.max_cache_frames = int(max_cache_frames or (24 * chunk_size))

    n_full = (t_ctx // chunk_size) * chunk_size
    if n_full <= 0:
        return state

    ctx = clean_latents[:, :, :n_full]
    cond = cond_seq[:, :n_full]
    t0 = torch.zeros(b, n_full, device=device, dtype=dtype)
    _, kv = net.forward_with_cache(
        ctx,
        t0,
        cond,
        past_kv_list=None,
        current_position_offset=0,
        return_kv=True,
        chunk_size=chunk_size,
        enable_grad=enable_grad,
    )
    state.cache = list(kv)
    state.cache_frames = n_full
    _maybe_evict(denoiser, state)
    return state


def append_clean_chunk(
    denoiser: DiffusionForcingDenoiser,
    state: ScoreCacheState,
    chunk_latents: torch.Tensor,
    chunk_cond: torch.Tensor,
    *,
    enable_grad: bool = False,
) -> ScoreCacheState:
    """Append a finished clean chunk into the cache at ``t = 0``."""
    net = denoiser.net
    b = chunk_latents.shape[0]
    n = chunk_latents.shape[2]
    t0 = torch.zeros(b, n, device=chunk_latents.device, dtype=chunk_latents.dtype)
    _, kv_new = net.forward_with_cache(
        chunk_latents,
        t0,
        chunk_cond,
        past_kv_list=state.cache,
        current_position_offset=state.cache_frames,
        return_kv=True,
        chunk_size=denoiser.df_chunk_size,
        enable_grad=enable_grad,
    )
    state.cache = DiffusionForcingDenoiser._append_kv_cache(state.cache, kv_new)
    state.cache_frames += n
    _maybe_evict(denoiser, state)
    return state


def _maybe_evict(denoiser: DiffusionForcingDenoiser, state: ScoreCacheState) -> None:
    if state.cache_frames <= state.max_cache_frames:
        return
    net = denoiser.net
    p_t, p_h, p_w = net.x_embedder.patch_size
    _, h_total, w_total = net.x_embedder.input_size
    tokens_per_frame = (h_total // p_h) * (w_total // p_w)
    drop = min(state.cache_frames - state.max_cache_frames, state.cache_frames - state.sink_frames)
    if drop <= 0:
        return
    state.cache = DiffusionForcingDenoiser._evict_and_shift_cache(
        state.cache,
        drop,
        tokens_per_frame,
        net.feat_rope,
        sink_frames=state.sink_frames,
    )
    state.cache_frames -= drop


def predict_with_cache(
    denoiser: DiffusionForcingDenoiser,
    state: ScoreCacheState,
    noisy_latents: torch.Tensor,
    t_frame: torch.Tensor,
    cond_seq: torch.Tensor,
    *,
    enable_grad: bool = False,
    cond_drop: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Predict velocity on the current window attending to ``state.cache``."""
    v, _ = denoiser.net.forward_with_cache(
        noisy_latents,
        t_frame,
        cond_seq,
        past_kv_list=state.cache,
        current_position_offset=state.cache_frames,
        return_kv=False,
        chunk_size=denoiser.df_chunk_size,
        cond_drop=cond_drop,
        enable_grad=enable_grad,
    )
    return v
