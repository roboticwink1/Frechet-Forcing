"""LingBot-World's deployed causal-fast sampler, made trainable (call ``use_lingbot()`` first).

``LingBotStream`` is ``wan_ff.rollout.WanStream`` (free rollout with gradients through the final
step of the last blocks, generative anchoring) on LingBot's DiT and sampling loop
(``WanI2VCausal._generate_causal_fast``): chunks of 3 latents, the 4-rung ladder
``timesteps[[0, 250, 500, 750]]`` of the shift-5 flow schedule, x0 = x_t - sigma v, KV cache
re-committed at t = 0, local attention 18 latents with a 6-latent sink. Conditioning per chunk:
umT5 context, the image condition ``y`` (mask + VAE latents of the first frame and black frames)
and the Plücker embedding of the camera path, both sliced at the chunk's latent position.

Latents are ``(B, T, C, H, W)`` as in ``wan_ff``; LingBot's DiT takes lists of ``(C, T, H, W)``,
so the batch is 1 clip per rank.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from einops import rearrange

from lingbot_ff import FRAME_TOKENS, FRAMES_PER_BLOCK, H, LATENT_HW, W
from wan_ff.rollout import WanStream


@dataclass
class LingBotConfig:
    timesteps_index: Sequence[int] = (0, 250, 500, 750)
    shift: float = 5.0
    local_attn_size: int = 18
    sink_size: int = 6
    context_noise: int = 0


def load_lingbot(ckpt_dir: str, cfg: LingBotConfig, dtype=torch.float32):
    from wan.configs import WAN_CONFIGS
    from wan.image2video import load_dit_model
    from wan.modules.model_fast import WanModelFast

    config = WAN_CONFIGS["i2v-1.3B"]
    return load_dit_model(WanModelFast, ckpt_dir, config.fast_checkpoint, config, dtype,
                          extra=dict(local_attn_size=cfg.local_attn_size, sink_size=cfg.sink_size))


def image_condition(y_head: torch.Tensor, n_latents: int) -> torch.Tensor:
    """``(20, T, h, w)``: LingBot's first-frame mask (4 channels) and VAE latents of the first
    frame followed by black frames; ``y_head`` (T0, 16, h, w) is extended with its last latent."""
    lat = y_head.permute(1, 0, 2, 3)
    if n_latents > lat.shape[1]:
        lat = torch.cat([lat, lat[:, -1:].expand(-1, n_latents - lat.shape[1], -1, -1)], dim=1)
    lat = lat[:, :n_latents]
    mask = torch.zeros(4, n_latents, *lat.shape[2:], dtype=lat.dtype, device=lat.device)
    mask[:, 0] = 1
    return torch.cat([mask, lat], dim=0)


def _latent_poses(c2w: torch.Tensor, n_latents: int) -> torch.Tensor:
    """Frame-to-frame relative poses, one per latent, translations not yet normalised."""
    from wan.utils.cam_utils import compute_relative_poses, interpolate_camera_poses

    n = 4 * (n_latents - 1) + 1
    c2w = c2w[:n].double().cpu().numpy()
    poses = interpolate_camera_poses(
        src_indices=np.linspace(0, n - 1, n), src_rot_mat=c2w[:, :3, :3], src_trans_vec=c2w[:, :3, 3],
        tgt_indices=np.linspace(0, n - 1, n_latents),
    )
    return compute_relative_poses(poses, framewise=True, normalize_trans=False)


def trans_scale(c2w: torch.Tensor, n_latents: int) -> float:
    """LingBot's translation normaliser for a trajectory: the largest per-latent step."""
    return float(_latent_poses(c2w, n_latents)[:, :3, 3].norm(dim=-1).max())


def plucker(c2w: torch.Tensor, K: torch.Tensor, n_latents: int, scale: float | None = None) -> torch.Tensor:
    """``(1, 384, T, h, w)`` camera embedding of the first ``4 (T - 1) + 1`` frames of ``c2w``,
    exactly as LingBot's sampler builds it (poses resampled to one per latent, frame-to-frame
    relative, translations divided by their maximum norm, or by ``scale`` to share another
    trajectory's normalisation)."""
    from wan.utils.cam_utils import get_plucker_embeddings

    poses = _latent_poses(c2w, n_latents)
    s = trans_scale(c2w, n_latents) if scale is None else scale
    if s > 0:
        poses[:, :3, 3] = poses[:, :3, 3] / s
    poses = poses.to(K.device)
    emb = get_plucker_embeddings(poses, K.view(1, 4).expand(n_latents, 4).float(), H, W)  # (T, H, W, 6)
    h, w = LATENT_HW
    emb = rearrange(emb, "f (h c1) (w c2) c -> 1 (c c1 c2) f h w", c1=H // h, c2=W // w)
    return emb


class LingBotStream(WanStream):
    def __init__(self, model, cfg: LingBotConfig):
        from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler

        self.model = model
        self.cfg = cfg
        sched = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1, use_dynamic_shifting=False)
        sched.set_timesteps(1000, shift=cfg.shift)
        self.all_t = sched.timesteps.double().cpu()
        self.all_sigma = sched.sigmas.double().cpu()
        self.steps = self.all_t[list(cfg.timesteps_index)]
        self.kv = None
        self.xattn = None
        self._xattn_ready = False
        self._cache_in_graph = False

    def sigma(self, t) -> float:
        return float(self.all_sigma[torch.argmin((self.all_t - float(t)).abs())])

    def reset(self, batch: int, dtype, device) -> None:
        size = self.cfg.local_attn_size * FRAME_TOKENS
        n_layers, heads, dim = len(self.model.blocks), self.model.num_heads, self.model.dim // self.model.num_heads
        self.kv = [
            {"k": torch.zeros([batch, size, heads, dim], dtype=dtype, device=device),
             "v": torch.zeros([batch, size, heads, dim], dtype=dtype, device=device),
             "global_end_index": torch.tensor([0], dtype=torch.long, device=device),
             "local_end_index": torch.tensor([0], dtype=torch.long, device=device)}
            for _ in range(n_layers)
        ]
        self.xattn = [
            {"k": torch.zeros([batch, self.model.text_len, heads, dim], dtype=dtype, device=device),
             "v": torch.zeros([batch, self.model.text_len, heads, dim], dtype=dtype, device=device),
             "is_init": torch.tensor(0, dtype=torch.int32, device=device)}
            for _ in range(n_layers)
        ]
        self._xattn_ready = False
        self._cache_in_graph = False

    def _call(self, x, cond, t, start_frame: int):
        f = x.shape[1]
        flow = self.model(
            x=[x[0].permute(1, 0, 2, 3)],
            t=torch.tensor([float(t)], device=x.device),
            context=[cond["context"]],
            seq_len=f * FRAME_TOKENS,
            y=[cond["y"][:, start_frame : start_frame + f].to(x.dtype)],
            dit_cond_dict={"c2ws_plucker_emb": (cond["plucker"][:, :, start_frame : start_frame + f].to(x.dtype),)},
            kv_cache=self.kv,
            crossattn_cache=self.xattn,
            current_start=start_frame * FRAME_TOKENS,
            max_attention_size=self.cfg.local_attn_size * FRAME_TOKENS,
            frame_seqlen=FRAME_TOKENS,
            cross_attn_first_call=not self._xattn_ready,
        )[0]
        self._xattn_ready = True
        self._cache_in_graph |= torch.is_grad_enabled()
        x0 = x[0].permute(1, 0, 2, 3).float() - self.sigma(t) * flow.float()
        return x0.permute(1, 0, 2, 3).unsqueeze(0).to(x.dtype)

    @torch.no_grad()
    def commit(self, block: torch.Tensor, cond, start_frame: int) -> None:
        # LingBot's attention reads a view of the KV cache, which flash-attention saves for the
        # backward pass; give later in-place cache writes fresh tensors after a gradient call
        if self._cache_in_graph:
            for layer in self.kv:
                layer["k"], layer["v"] = layer["k"].detach().clone(), layer["v"].detach().clone()
            self._cache_in_graph = False
        super().commit(block, cond, start_frame)

    def _add_noise(self, x0: torch.Tensor, t) -> torch.Tensor:
        s = self.sigma(t)
        return ((1.0 - s) * x0.float() + s * torch.randn_like(x0, dtype=torch.float32)).to(x0.dtype)

    def anchor_step_index(self, anchor_t: float) -> int:
        sig = torch.tensor([self.sigma(t) for t in self.steps])
        return int((sig - float(anchor_t)).abs().argmin())


__all__ = ["FRAMES_PER_BLOCK", "LingBotConfig", "LingBotStream", "image_condition", "load_lingbot", "plucker", "trans_scale"]
