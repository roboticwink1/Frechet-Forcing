"""Distribution Matching Distillation with the frozen base model as teacher (DMD, self-teacher).

The DMD baseline of Table 1: Self Forcing's DMD objective on MiniWorld's deployed rollout. The
real score is the frozen base model; the fake score (critic) starts from it and is trained by
flow matching on the student's own rollouts. Both score the graded chunks of the same rollout
L_ctx uses, reading its clean history through a KV cache with the clip's conditioning. DMD and
FF differ only in the supervision: the teacher's score here, real-data statistics in FF.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch

from miniworld.posttrain.common import no_cond_dropout
from miniworld.posttrain.fd_roll import LatentRollConfig, _rollout
from miniworld.posttrain.score_cache import predict_with_cache, prefill_clean_cache
from miniworld.posttrain.selfroll import _window_timesteps


@dataclass
class DMDConfig:
    t_min: float = 0.02  # uniform score timestep, before the model's timestep shift
    t_max: float = 0.98
    max_cache_chunks: int = 24
    sink_frames: int = 1


def _history_state(net, scored: torch.Tensor, cond_seq: torch.Tensor, graded_from: int, cfg: DMDConfig):
    chunk = int(net.df_chunk_size)
    return prefill_clean_cache(
        net,
        scored[:, :, :graded_from].detach(),
        cond_seq[:, :graded_from],
        max_cache_frames=int(cfg.max_cache_chunks) * chunk,
        sink_frames=int(cfg.sink_frames),
    )


def dmd_loss(
    student,
    teacher,
    critic,
    latents: torch.Tensor,
    cond_seq: torch.Tensor,
    roll: LatentRollConfig,
    cfg: DMDConfig,
) -> Tuple[torch.Tensor, Dict[str, object]]:
    """Generator DMD loss on the graded chunks of a free rollout.

    Returns the loss and a context dict for ``critic_loss`` (the detached graded chunks, their
    history and conditioning) so the critic trains on the same samples.
    """
    scored, frames, graded_from, _ = _rollout(student, latents, cond_seq, roll, grad_chunks=int(roll.grad_chunks))
    x = scored[:, :, graded_from:frames]
    cond_x = cond_seq[:, graded_from:frames]
    b, _, n = x.shape[:3]
    with torch.no_grad(), no_cond_dropout(teacher, critic):
        t = torch.empty(b, 1, device=x.device).uniform_(float(cfg.t_min), float(cfg.t_max))
        t = student.shift_timestep(t, float(student.timestep_shift)).expand(b, n).to(x.dtype)
        t_view = t.view(b, 1, n, 1, 1)
        z = (1.0 - t_view) * x.detach() + t_view * torch.randn_like(x)
        x0 = {}
        for name, net in (("real", teacher), ("fake", critic)):
            state = _history_state(net, scored, cond_seq, graded_from, cfg)
            v = predict_with_cache(net, state, z, t, cond_x)
            x0[name] = (z.float() + t_view.float() * v.float())
            del state
        # Self Forcing's normaliser: mean absolute distance to the teacher's estimate
        scale = (x.detach().float() - x0["real"]).abs().mean(dim=(1, 2, 3, 4), keepdim=True).clamp_min(1e-6)
        grad = (x0["fake"] - x0["real"]) / scale
        grad = torch.nan_to_num(grad)
    target = (x.float() - grad).detach()
    loss = 0.5 * torch.nn.functional.mse_loss(x.float(), target)
    ctx = {"x": x.detach(), "scored": scored.detach(), "graded_from": graded_from, "cond_seq": cond_seq}
    stats = {
        "dmd_loss": float(loss.detach()),
        "dmd_grad_norm": float(grad.norm() / grad.numel() ** 0.5),
        "dmd_t_mean": float(t.mean()),
        "dmd_graded_from": float(graded_from),
        "dmd_rollout_frames": float(frames),
    }
    return loss, ctx | {"stats": stats}


def critic_loss(critic, ctx: Dict[str, object], cfg: DMDConfig) -> torch.Tensor:
    """Flow-matching loss of the critic on the student's graded chunks, given their history."""
    x = ctx["x"]
    b, _, n = x.shape[:3]
    cond_seq = ctx["cond_seq"]
    graded_from = int(ctx["graded_from"])
    with no_cond_dropout(critic):
        state = _history_state(critic, ctx["scored"], cond_seq, graded_from, cfg)
        t = _window_timesteps(critic, b, n, x.device, x.dtype)
        t_view = t.view(b, 1, n, 1, 1)
        eps = torch.randn_like(x)
        z = (1.0 - t_view) * x + t_view * eps
        v = predict_with_cache(critic, state, z, t, cond_seq[:, graded_from : graded_from + n], enable_grad=True)
    return ((x - eps).float() - v.float()).pow(2).mean()
