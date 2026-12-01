"""Fréchet Forcing post-training entry point (L_anc + L_ctx + L_real; DMD self-teacher baseline)."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
from einops import rearrange
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from miniworld.conditioning.actions import ConditioningConfig, build_cond_seq_for_batch
from miniworld.data.droid import build_droid_dataset
from miniworld.data.mix import add_mix_dataset_args, build_configured_pose_dataset
from miniworld.eval.manifold import ManifoldProbe
from miniworld.posttrain.common import (
    add_model_args,
    add_resume_arg,
    allreduce_grads,
    cleanup_distributed,
    clone_trainable_student,
    is_main_process,
    latest_step_checkpoint,
    load_posttrain_student_ckpt,
    load_teacher,
    save_posttrain_checkpoint,
    setup_distributed,
    unwrap_model,
)
from miniworld.posttrain.dmd import DMDConfig, critic_loss, dmd_loss
from miniworld.posttrain.fd_loss import load_judge
from miniworld.posttrain.fd_roll import (
    FDRollConfig,
    LatentRollConfig,
    fd_roll_loss,
    hybrid_roll_loss,
    latent_roll_loss,
    warm_start_hybrid_moments,
    warm_start_latent_moments,
    warm_start_moments,
)
from miniworld.posttrain.latent_fd import load_latent_judge
from miniworld.posttrain.selfroll import (
    ANCHOR_GRIDS,
    ANCHOR_ROLLOUTS,
    HISTORY_MODES,
    SelfRollConfig,
    context_drift,
    selfroll_loss,
)
from miniworld.posttrain.staircase_rollout import staircase_rollout
from miniworld.posttrain.wandb_log import (
    add_wandb_args,
    decode_latent_uint8,
    finish_wandb,
    hstack_uint8,
    init_posttrain_wandb,
    load_rank0_vae,
    log_metrics,
    log_videos,
)
from miniworld.vae.codec import load_wan22_vae, print0, vae_encode

CKPT_PREFIX = "selfroll"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Fréchet Forcing post-training")
    add_model_args(parser)
    add_mix_dataset_args(parser)
    add_wandb_args(parser, image_log_every=200)
    add_resume_arg(parser)
    parser.add_argument("--teacher_checkpoint", required=True)
    parser.add_argument("--vae_checkpoint", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--dataset", choices=["re10k", "sekai", "mix", "droid"], default="mix")
    parser.add_argument(
        "--episode_below", type=int, default=None,
        help="DROID: train on episodes with a lower index only.",
    )
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--pose_dir", default=None)
    parser.add_argument("--dataset_filter_cache_dir", default=None)
    parser.add_argument("--latent_frames", type=int, default=96)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--lr_warmup_steps", type=int, default=0)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--save_every", type=int, default=500)

    # Generative Anchoring (L_anc)
    parser.add_argument("--self_chunks_min", type=int, default=1)
    parser.add_argument("--self_chunks_max", type=int, default=40)
    parser.add_argument("--sup_chunks", type=int, default=4)
    parser.add_argument("--history_mode", choices=list(HISTORY_MODES), default="anchored")
    parser.add_argument("--anchor_t", type=float, default=0.7)
    parser.add_argument(
        "--anchor_t_max",
        type=float,
        default=None,
        help="Sample the history noise level uniformly from [anchor_t, anchor_t_max] each step "
        "(Resampling Forcing-style degradation); fixed at anchor_t when unset",
    )
    parser.add_argument("--anchor_steps", type=int, default=4)
    parser.add_argument("--anchor_grid", choices=list(ANCHOR_GRIDS), default="ladder")
    parser.add_argument("--anchor_rollout", choices=list(ANCHOR_ROLLOUTS), default="staircase")
    parser.add_argument("--anchor_every", type=int, default=4)
    parser.add_argument("--gt_history_prob", type=float, default=0.0)
    parser.add_argument("--gt_adjacent_chunks", type=int, default=0)
    parser.add_argument("--history_len", type=int, default=1)
    parser.add_argument("--ladder_steps", type=int, default=8)
    parser.add_argument("--ladder_ar_step", type=int, default=1)
    parser.add_argument("--stream_inflight_chunks", type=int, default=8)
    parser.add_argument("--stream_max_cache_chunks", type=int, default=24)
    parser.add_argument("--stream_sink_size", type=int, default=1)

    # Periodic rollout probe
    parser.add_argument("--probe_chunks", type=int, default=44)
    parser.add_argument("--probe_every", type=int, default=50)
    parser.add_argument("--manifold_probe", type=int, default=1)
    parser.add_argument("--manifold_frame_stride", type=int, default=4)
    parser.add_argument("--manifold_segments", type=int, default=3)
    parser.add_argument("--manifold_ref_clips", type=int, default=4)

    # Perceptual Fréchet Distance (L_real)
    parser.add_argument("--fd_stats", default=None)
    parser.add_argument("--fd_weight", type=float, default=1.0)
    parser.add_argument("--fd_every", type=int, default=2)
    parser.add_argument("--fd_chunks_min", type=int, default=8)
    parser.add_argument("--fd_chunks_max", type=int, default=40)
    parser.add_argument("--fd_grad_chunks", type=int, default=2)
    parser.add_argument("--fd_decode_chunks", type=int, default=3)
    parser.add_argument("--fd_frame_stride", type=int, default=1)
    parser.add_argument("--fd_beta", type=float, default=0.999)
    parser.add_argument("--fd_warmup_batches", type=int, default=8)

    # Contextual Fréchet Distance in VAE latent space (L_ctx)
    parser.add_argument("--latent_fd_stats", default=None)
    parser.add_argument("--latent_fd_weight", type=float, default=1.0)
    parser.add_argument("--latent_fd_chunks_min", type=int, default=40)
    parser.add_argument("--latent_fd_chunks_max", type=int, default=40)
    parser.add_argument("--latent_fd_grad_chunks", type=int, default=8)
    parser.add_argument("--latent_fd_score_chunks", type=int, default=0)
    parser.add_argument("--latent_fd_beta", type=float, default=0.99)
    parser.add_argument("--latent_fd_warmup_batches", type=int, default=8)
    parser.add_argument("--latent_fd_ramp_steps", type=int, default=200)

    parser.add_argument("--fm_weight", type=float, default=1.0)
    # DMD (self-teacher) baseline: frozen base model as real score, critic initialised from it
    parser.add_argument("--dmd_weight", type=float, default=0.0)
    parser.add_argument("--dmd_chunks", type=int, default=40, help="rollout length in chunks")
    parser.add_argument("--dmd_grad_chunks", type=int, default=8)
    parser.add_argument("--dmd_t_min", type=float, default=0.02)
    parser.add_argument("--dmd_t_max", type=float, default=0.98)
    parser.add_argument("--critic_lr", type=float, default=2e-6)
    parser.add_argument("--critic_steps", type=int, default=1, help="critic updates per generator step")
    parser.add_argument("--diag_grad_cos_every", type=int, default=0)
    parser.add_argument("--metrics_jsonl", default=None)
    parser.add_argument("--viz_seed", type=int, default=1234)
    return parser.parse_args()


def ckpt_meta(student, args: argparse.Namespace, clip_len: int, max_self: int) -> Dict[str, object]:
    rope = int(getattr(student, "trained_num_frames", clip_len))
    return {
        "latent_frames": rope,
        "trained_num_frames": rope,
        "selfroll_clip_latents": clip_len,
        "selfroll_self_chunks_max": max_self,
        "selfroll_sup_chunks": int(args.sup_chunks),
        "selfroll_history_mode": str(args.history_mode),
        "selfroll_anchor_t": float(args.anchor_t),
        "selfroll_anchor_steps": int(args.anchor_steps),
        "selfroll_anchor_grid": str(args.anchor_grid),
        "selfroll_anchor_rollout": str(args.anchor_rollout),
        "selfroll_anchor_every": int(args.anchor_every),
        "selfroll_gt_history_prob": float(args.gt_history_prob),
        "selfroll_gt_adjacent_chunks": int(args.gt_adjacent_chunks),
    }


def build_dataset(args: argparse.Namespace):
    num_raw_frames = 4 * (int(args.latent_frames) - 1) + 1
    if args.dataset == "droid":
        dataset = build_droid_dataset(args, num_frames=num_raw_frames, randomize=True, color_aug=False)
        args.use_action_cond = True
        args.use_pose_cond = False
        args.cond_dim = 4 * int(dataset.d_action)
        args.cond_per_token = False
        return dataset
    args.use_action_cond = False
    args.use_pose_cond = True
    args.cond_dim = 4 * 6 * 2 * int(args.pose_enc_freq)
    args.cond_per_token = True
    return build_configured_pose_dataset(
        args, num_frames=num_raw_frames, randomize=True, color_aug=False
    )


def encode_batch(
    args: argparse.Namespace, vae, batch: Dict[str, torch.Tensor], device: torch.device, n_latent: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    videos = batch["videos"].to(device)
    poses = batch.get("poses")
    actions = batch.get("actions")
    if poses is not None:
        poses = poses.to(device)
    if actions is not None:
        actions = actions.to(device)
    with torch.no_grad():
        latents = vae_encode(vae, rearrange(videos, "b t h w c -> b c t h w").contiguous())
        latents = latents[:, :, :n_latent]
        _, _, _, h_lat, w_lat = latents.shape
        cond_seq = build_cond_seq_for_batch(
            cfg=ConditioningConfig(args.use_pose_cond, args.use_action_cond, args.pose_enc_freq),
            poses=poses,
            actions=actions,
            t_latent=latents.shape[2],
            h_lat=h_lat,
            w_lat=w_lat,
        )
    return latents, cond_seq


def grad_global_norm(model: torch.nn.Module) -> float:
    grads = [p.grad.norm() for p in model.parameters() if p.grad is not None]
    return float(torch.norm(torch.stack(grads))) if grads else 0.0


def flat_grad(model: torch.nn.Module) -> torch.Tensor:
    return torch.cat([
        (p.grad if p.grad is not None else torch.zeros_like(p)).detach().float().flatten()
        for p in model.parameters()
    ])


@torch.no_grad()
def rgb_tail_stats(vae, rolled: torch.Tensor, gt: torch.Tensor, tail_latents: int = 16) -> Dict[str, float]:
    """Per-channel mean and spatial std of the decoded rollout tail vs ground truth."""
    n = rolled.shape[2]
    start = max(0, n - tail_latents - 1)
    out: Dict[str, float] = {}
    for name, z in (("roll", rolled), ("gt", gt[:, :, :n])):
        rgb = vae.decode(z[:1, :, start:n].float())[0]
        frames = ((rgb.float().clamp(-1, 1) + 1) * 0.5)[:, 4:]
        mean = frames.mean(dim=(1, 2, 3))
        for c, ch in enumerate("rgb"):
            out[f"rgb_{name}_{ch}"] = float(mean[c])
        out[f"rgb_{name}_spatial_std"] = float(frames.std(dim=(2, 3)).mean())
    out["rgb_gap_max"] = max(abs(out[f"rgb_roll_{c}"] - out[f"rgb_gt_{c}"]) for c in "rgb")
    out["rgb_std_ratio"] = out["rgb_roll_spatial_std"] / max(out["rgb_gt_spatial_std"], 1e-6)
    return out


def fd_ramp_weight(step: int, target: float, warmup: int, ramp: int) -> float:
    """Linearly ramp ``target`` weight after ``warmup`` steps over ``ramp`` steps."""
    if ramp <= 0:
        return target
    live = step - max(0, warmup)
    if live < 0:
        return 0.0
    return target * min(1.0, (live + 1) / ramp)


@torch.no_grad()
def cond_sensitivity(
    student,
    latents: torch.Tensor,
    cond_seq: torch.Tensor,
    args: argparse.Namespace,
    chunk: int,
    *,
    alt_cond: Optional[torch.Tensor] = None,
    chunks: int = 8,
) -> Tuple[Dict[str, float], torch.Tensor, torch.Tensor]:
    """Measure rollout sensitivity to pose/action conditioning relative to initial noise."""
    frames = min(int(chunks) * chunk, latents.shape[2])
    frames = (frames // chunk) * chunk
    noise = torch.randn_like(latents[:, :, :frames])
    if alt_cond is not None:
        shifted = alt_cond[:, : cond_seq.shape[1]]
    elif cond_seq.shape[0] > 1:
        shifted = torch.roll(cond_seq, shifts=1, dims=0)
    else:
        shifted = cond_seq.flip(1)

    def roll(cond: torch.Tensor, seed_noise: torch.Tensor) -> torch.Tensor:
        return staircase_rollout(
            student,
            latents,
            cond,
            total_len=frames,
            history_len=int(args.history_len),
            num_steps=int(args.ladder_steps),
            ar_step=int(args.ladder_ar_step),
            inflight_chunks=int(args.stream_inflight_chunks),
            max_cache_chunks=int(args.stream_max_cache_chunks),
            sink_frames=int(args.stream_sink_size),
            grad_outer_steps=0,
            noise=seed_noise,
        ).latents[:, :, :frames]

    base = roll(cond_seq, noise)
    other_cond = roll(shifted, noise)
    other_noise = roll(cond_seq, torch.randn_like(noise))
    from_cond = float((base - other_cond).abs().mean())
    from_noise = float((base - other_noise).abs().mean())
    parts = {
        "cond_sensitivity": from_cond / max(from_noise, 1e-8),
        "cond_from_pose": from_cond,
        "cond_from_noise": from_noise,
        "cond_base_scale": float(base.abs().mean()),
    }
    return parts, base, other_cond


def probe_horizon(args: argparse.Namespace, chunk: int, latents: torch.Tensor) -> int:
    frames = min(int(args.probe_chunks) * chunk, latents.shape[2])
    return (frames // chunk) * chunk


@torch.no_grad()
def run_probe(
    student,
    latents: torch.Tensor,
    cond_seq: torch.Tensor,
    args: argparse.Namespace,
    chunk: int,
    probe: Optional[ManifoldProbe] = None,
    vae=None,
) -> Tuple[Dict[str, float], torch.Tensor]:
    """Evaluate drift on a fixed clip at a fixed long horizon with fixed noise."""
    was_training = student.training
    student.eval()
    frames = probe_horizon(args, chunk, latents)
    gen = torch.Generator(device="cpu").manual_seed(int(args.viz_seed))
    noise = torch.randn(latents.shape, generator=gen).to(latents.device, latents.dtype)
    out = staircase_rollout(
        student,
        latents,
        cond_seq,
        total_len=frames,
        history_len=int(args.history_len),
        num_steps=int(args.ladder_steps),
        ar_step=int(args.ladder_ar_step),
        inflight_chunks=int(args.stream_inflight_chunks),
        max_cache_chunks=int(args.stream_max_cache_chunks),
        sink_frames=int(args.stream_sink_size),
        grad_outer_steps=0,
        noise=noise,
    )
    if was_training:
        student.train()
    rolled = out.latents[:, :, :frames]
    stats = context_drift(rolled, latents[:, :, :frames], chunk)
    stats["probe_frames"] = float(frames)
    if probe is not None and vae is not None and probe.reference is not None:
        stats.update(probe.score_segments(vae, rolled))
    if vae is not None:
        stats.update(rgb_tail_stats(vae, rolled, latents))
    return stats, rolled


def log_cond_video(
    run,
    vae,
    gt: torch.Tensor,
    base: torch.Tensor,
    other_cond: torch.Tensor,
    step: int,
    fps: int,
) -> None:
    if run is None or vae is None:
        return
    try:
        clips = [
            decode_latent_uint8(vae, gt[:, :, : base.shape[2]], max_frames=33),
            decode_latent_uint8(vae, base, max_frames=33),
            decode_latent_uint8(vae, other_cond, max_frames=33),
        ]
        log_videos(
            run,
            {
                "probe/cond_swap": (
                    hstack_uint8(clips),
                    "left GT | middle rollout on real poses | right same noise, another clip's poses",
                )
            },
            step,
            fps=fps,
        )
    except Exception as exc:  # noqa: BLE001
        print0(f"[W&B] cond video failed ({exc})")


def log_probe_video(run, vae, rolled: torch.Tensor, gt: torch.Tensor, step: int, fps: int) -> None:
    if run is None or vae is None:
        return
    try:
        clips = [
            decode_latent_uint8(vae, gt, max_frames=33),
            decode_latent_uint8(vae, rolled, max_frames=33),
        ]
        log_videos(
            run,
            {"probe/gt_vs_rollout": (hstack_uint8(clips), "left GT | right self-rollout (tail)")},
            step,
            fps=fps,
        )
    except Exception as exc:  # noqa: BLE001
        print0(f"[W&B] probe video failed ({exc})")


def main() -> None:
    args = parse_args()
    dist_info = setup_distributed()
    device = torch.device(f"cuda:{dist_info['local_rank']}" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed + int(dist_info["rank"]))
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    clip_len = int(args.latent_frames)
    dataset = build_dataset(args)
    sampler = DistributedSampler(dataset, shuffle=True, drop_last=True) if dist_info["distributed"] else None
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=0,
        drop_last=True,
    )
    vae = load_wan22_vae(args)

    teacher, meta = load_teacher(args.teacher_checkpoint, args, device)
    student = clone_trainable_student(teacher)
    critic = critic_opt = None
    if float(args.dmd_weight) > 0:
        critic = clone_trainable_student(teacher)
        critic_opt = torch.optim.AdamW(critic.parameters(), lr=args.critic_lr, weight_decay=0.0, betas=(0.9, 0.95))
        dmd_cfg = DMDConfig(
            t_min=float(args.dmd_t_min), t_max=float(args.dmd_t_max),
            max_cache_chunks=int(args.stream_max_cache_chunks), sink_frames=int(args.stream_sink_size),
        )
        print0(f"[SelfRoll] DMD self-teacher: weight={args.dmd_weight} rollout={args.dmd_chunks} chunks "
               f"grad={args.dmd_grad_chunks} critic_lr={args.critic_lr} x{args.critic_steps}")
    else:
        del teacher
    chunk = int(student.df_chunk_size)
    max_self = min(int(args.self_chunks_max), (clip_len - int(args.sup_chunks) * chunk) // chunk)
    if max_self < int(args.self_chunks_min):
        raise ValueError(
            f"self_chunks_min={args.self_chunks_min} leaves no room in a {clip_len}-latent clip "
            f"with sup_chunks={args.sup_chunks}"
        )
    print0(
        f"[SelfRoll] clip={clip_len} chunk={chunk} self_chunks=[{args.self_chunks_min},{max_self}] "
        f"sup_chunks={args.sup_chunks} history={args.history_mode} "
        f"anchor_t={args.anchor_t}x{args.anchor_steps}/{args.anchor_grid}/"
        f"{args.anchor_rollout} every={args.anchor_every} "
        f"gt_prob={args.gt_history_prob} gt_adjacent={args.gt_adjacent_chunks}"
    )

    optimizer = torch.optim.AdamW(
        student.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95)
    )

    out_dir = Path(args.output_dir)
    step = 0
    resumed: Dict[str, object] = {}
    if args.resume:
        resume_path = latest_step_checkpoint(args.output_dir, CKPT_PREFIX)
        if resume_path is None:
            print0(f"[SelfRoll] --resume set but no {CKPT_PREFIX}_*.pt / last.pt; starting fresh")
        else:
            step = load_posttrain_student_ckpt(resume_path, student, None, optimizer, extras=resumed)

    run = init_posttrain_wandb(args, extra_config={"teacher_meta": {k: str(v) for k, v in meta.items()}})
    viz_vae = load_rank0_vae(args.vae_checkpoint) if is_main_process() and args.image_log_every else None
    manifold = (
        ManifoldProbe.build(
            device,
            decode_chunk=chunk,
            frame_stride=int(args.manifold_frame_stride),
            _segments=int(args.manifold_segments),
        )
        if is_main_process() and args.manifold_probe
        else None
    )

    judges = [
        load_judge(path.strip(), device, beta=float(args.fd_beta))
        for path in str(args.fd_stats).split(",")
        if path.strip()
    ] if args.fd_stats else []
    if judges:
        spaces = ", ".join(f"{j.name}({j.dim}d)" for j in judges)
        print0(
            f"[SelfRoll] distributional term on: {spaces} beta={args.fd_beta} "
            f"weight={args.fd_weight} every={args.fd_every} "
            f"(warming moments for {args.fd_warmup_batches} steps)"
        )
    latent_judges = [
        load_latent_judge(path.strip(), device, beta=float(args.latent_fd_beta))
        for path in str(args.latent_fd_stats or "").split(",")
        if path.strip()
    ]
    if len({j.name for j in latent_judges}) != len(latent_judges):
        raise ValueError("--latent_fd_stats lists two references in the same space; their moments would collide")
    for judge in latent_judges:
        print0(
            f"[SelfRoll] latent distributional term on: {judge.name} {judge.dim}d "
            f"window={judge.window} drop_first={judge.drop_first} centred={judge.centred} "
            f"beta={args.latent_fd_beta} weight={args.latent_fd_weight} "
            f"grad_chunks={args.latent_fd_grad_chunks} "
            f"(warming moments for {args.latent_fd_warmup_batches} steps)"
        )
    hybrid = bool(judges and latent_judges)
    if hybrid:
        print0(
            f"[SelfRoll] hybrid: pixel judges score the last {args.fd_decode_chunks} chunks of "
            f"the latent rollout (stride {args.fd_frame_stride}); --fd_every and "
            f"--fd_chunks_* are ignored"
        )
    fd_warm_until = int(args.fd_warmup_batches)
    latent_warm_until = int(args.latent_fd_warmup_batches)
    if step > 0:
        saved = resumed.get("moment_emas") or {}
        for kind, group, warm in (("pixel", judges, "fd"), ("latent", latent_judges, "latent")):
            for j in group:
                state = saved.get(f"{kind}/{j.name}")
                if state is not None:
                    j.ema.mu = state["mu"].to(j.ema.mu.device)
                    j.ema.m2 = state["m2"].to(j.ema.m2.device)
                    j.ema.count = int(state["count"])
                    print0(f"[SelfRoll] restored {kind}/{j.name} moments ({j.ema.count} windows)")
                elif warm == "fd":
                    fd_warm_until = step + int(args.fd_warmup_batches)
                else:
                    latent_warm_until = step + int(args.latent_fd_warmup_batches)
        if latent_judges and latent_warm_until > step:
            print0(f"[SelfRoll] no saved latent moments; re-warming until step {latent_warm_until}")

    def moment_state() -> Dict[str, object]:
        emas = {f"pixel/{j.name}": j.ema for j in judges}
        emas.update({f"latent/{j.name}": j.ema for j in latent_judges})
        return {
            "moment_emas": {
                k: {"mu": e.mu.detach().cpu(), "m2": e.m2.detach().cpu(), "count": int(e.count)}
                for k, e in emas.items()
            }
        }

    if critic is not None and step > 0:
        print0("[SelfRoll] resumed run: the DMD critic is not checkpointed and restarts from the base model")
    if float(args.fm_weight) == 0.0 and not latent_judges and not judges and critic is None:
        raise ValueError("fm_weight=0 leaves no objective; set --latent_fd_stats or --fd_stats")

    data_iter = iter(loader)
    epoch = 0
    probe_batch: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    alt_cond: Optional[torch.Tensor] = None
    ref_clips: list[torch.Tensor] = []
    rng = random.Random(args.seed)

    while step < args.steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            epoch += 1
            if sampler is not None:
                sampler.set_epoch(epoch)
            data_iter = iter(loader)
            batch = next(data_iter)

        with torch.autocast(device_type="cuda", dtype=dtype, enabled=torch.cuda.is_available()):
            latents, cond_seq = encode_batch(args, vae, batch, device, clip_len)
            if probe_batch is None:
                probe_batch = (latents.clone(), cond_seq.clone())
            elif alt_cond is None:
                alt_cond = cond_seq.clone()
            if manifold is not None and len(ref_clips) < int(args.manifold_ref_clips):
                ref_clips.append(latents[:1].clone())

            cfg = SelfRollConfig(
                self_chunks=rng.randint(int(args.self_chunks_min), max_self),
                sup_chunks=int(args.sup_chunks),
                history_len=int(args.history_len),
                num_steps=int(args.ladder_steps),
                ar_step=int(args.ladder_ar_step),
                inflight_chunks=int(args.stream_inflight_chunks),
                max_cache_chunks=int(args.stream_max_cache_chunks),
                sink_frames=int(args.stream_sink_size),
                history_mode="gt" if rng.random() < float(args.gt_history_prob) else args.history_mode,
                anchor_t=(
                    rng.uniform(float(args.anchor_t), float(args.anchor_t_max))
                    if args.anchor_t_max is not None
                    else float(args.anchor_t)
                ),
                anchor_steps=int(args.anchor_steps),
                anchor_grid=str(args.anchor_grid),
                anchor_rollout=str(args.anchor_rollout),
                anchor_every=int(args.anchor_every),
                gt_adjacent_chunks=int(args.gt_adjacent_chunks),
            )
        optimizer.zero_grad(set_to_none=True)

        fd_grad = 0.0
        if judges and not hybrid:
            with torch.autocast(device_type="cuda", dtype=dtype, enabled=torch.cuda.is_available()):
                fd_cfg = FDRollConfig(
                    self_chunks=rng.randint(int(args.fd_chunks_min), int(args.fd_chunks_max)),
                    grad_chunks=int(args.fd_grad_chunks),
                    decode_chunks=int(args.fd_decode_chunks),
                    frame_stride=int(args.fd_frame_stride),
                    history_len=int(args.history_len),
                    num_steps=int(args.ladder_steps),
                    ar_step=int(args.ladder_ar_step),
                    inflight_chunks=int(args.stream_inflight_chunks),
                    max_cache_chunks=int(args.stream_max_cache_chunks),
                    sink_frames=int(args.stream_sink_size),
                )
                if step < fd_warm_until:
                    seeded = warm_start_moments(
                        unwrap_model(student), vae, judges, latents, cond_seq, fd_cfg
                    )
                    fd_extra = {"fd_warmup_frames": float(seeded)}
                    fd_term = None
                elif (step + 1) % int(args.fd_every) == 0:
                    fd_term, fd_extra = fd_roll_loss(
                        student, vae, judges, latents, cond_seq, fd_cfg
                    )
                else:
                    fd_term, fd_extra = None, {}
            if fd_term is not None:
                (float(args.fd_weight) * fd_term).backward()
                fd_grad = grad_global_norm(student)

        latent_extra: Dict[str, float] = {}
        if latent_judges:
            with torch.autocast(device_type="cuda", dtype=dtype, enabled=torch.cuda.is_available()):
                lat_cfg = LatentRollConfig(
                    self_chunks=rng.randint(
                        int(args.latent_fd_chunks_min), int(args.latent_fd_chunks_max)
                    ),
                    grad_chunks=int(args.latent_fd_grad_chunks),
                    score_chunks=int(args.latent_fd_score_chunks),
                    history_len=int(args.history_len),
                    num_steps=int(args.ladder_steps),
                    ar_step=int(args.ladder_ar_step),
                    inflight_chunks=int(args.stream_inflight_chunks),
                    max_cache_chunks=int(args.stream_max_cache_chunks),
                    sink_frames=int(args.stream_sink_size),
                )
                pix_term = None
                if hybrid and step < max(latent_warm_until, fd_warm_until):
                    windows, pix_frames = warm_start_hybrid_moments(
                        unwrap_model(student), vae, latent_judges, judges, latents, cond_seq, lat_cfg,
                        decode_chunks=int(args.fd_decode_chunks),
                        frame_stride=int(args.fd_frame_stride),
                    )
                    latent_extra = {
                        "fd_warmup_windows": float(windows),
                        "fd_warmup_frames": float(pix_frames),
                    }
                    lat_term = None
                elif hybrid:
                    lat_term, pix_term, latent_extra = hybrid_roll_loss(
                        student, vae, latent_judges, judges, latents, cond_seq, lat_cfg,
                        decode_chunks=int(args.fd_decode_chunks),
                        frame_stride=int(args.fd_frame_stride),
                    )
                elif step < latent_warm_until:
                    seeded = warm_start_latent_moments(
                        unwrap_model(student), latent_judges, latents, cond_seq, lat_cfg
                    )
                    latent_extra = {"fd_warmup_windows": float(seeded)}
                    lat_term = None
                else:
                    lat_term, latent_extra = latent_roll_loss(
                        student, latent_judges, latents, cond_seq, lat_cfg
                    )
            if lat_term is not None:
                warm_steps = int(args.latent_fd_warmup_batches)
                if hybrid:
                    warm_steps = max(warm_steps, int(args.fd_warmup_batches))
                fd_w = fd_ramp_weight(
                    step, float(args.latent_fd_weight), warm_steps, int(args.latent_fd_ramp_steps)
                )
                if pix_term is not None:
                    pix_w = fd_ramp_weight(
                        step, float(args.fd_weight), warm_steps, int(args.latent_fd_ramp_steps)
                    )
                    (pix_w * pix_term).backward(retain_graph=True)
                    latent_extra["fd_weight_pixel"] = pix_w
                    latent_extra["fd_grad_pixel"] = grad_global_norm(student)
                (fd_w * lat_term).backward()
                latent_extra["fd_weight"] = fd_w
                key = "fd_grad_total" if pix_term is not None else "fd_grad_latent"
                latent_extra[key] = grad_global_norm(student)
                for judge in latent_judges:
                    latent_extra.update(judge.grad_diagnostics())

        dmd_extra: Dict[str, float] = {}
        if critic is not None:
            with torch.autocast(device_type="cuda", dtype=dtype, enabled=torch.cuda.is_available()):
                dmd_roll = LatentRollConfig(
                    self_chunks=int(args.dmd_chunks),
                    grad_chunks=int(args.dmd_grad_chunks),
                    history_len=int(args.history_len),
                    num_steps=int(args.ladder_steps),
                    ar_step=int(args.ladder_ar_step),
                    inflight_chunks=int(args.stream_inflight_chunks),
                    max_cache_chunks=int(args.stream_max_cache_chunks),
                    sink_frames=int(args.stream_sink_size),
                )
                gen_loss, dmd_ctx = dmd_loss(student, teacher, critic, latents, cond_seq, dmd_roll, dmd_cfg)
            (float(args.dmd_weight) * gen_loss).backward()
            dmd_extra = dmd_ctx.pop("stats")
            for _ in range(int(args.critic_steps)):
                critic_opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=dtype, enabled=torch.cuda.is_available()):
                    c_loss = critic_loss(critic, dmd_ctx, dmd_cfg)
                c_loss.backward()
                allreduce_grads(critic, dist_info)
                torch.nn.utils.clip_grad_norm_(critic.parameters(), args.max_grad_norm)
                critic_opt.step()
            dmd_extra["critic_loss"] = float(c_loss.detach())
            del dmd_ctx

        want_cos = (
            int(args.diag_grad_cos_every) > 0
            and (latent_extra.get("fd_grad_latent") or latent_extra.get("fd_grad_total"))
            and float(args.fm_weight) != 0.0
            and (step + 1) % int(args.diag_grad_cos_every) == 0
        )
        g_fd = flat_grad(student) if want_cos else None

        stats: Dict[str, float] = {}
        if float(args.fm_weight) != 0.0:
            with torch.autocast(device_type="cuda", dtype=dtype, enabled=torch.cuda.is_available()):
                loss, stats = selfroll_loss(student, latents, cond_seq, cfg)
            (float(args.fm_weight) * loss).backward()
        if g_fd is not None:
            g_fm = flat_grad(student) - g_fd
            stats["diag_cos_fd_fm"] = float(torch.nn.functional.cosine_similarity(g_fd, g_fm, dim=0))
            stats["diag_gn_fm"] = float(g_fm.norm())
            stats["diag_gn_fd"] = float(g_fd.norm())
            del g_fd, g_fm
        if judges and not hybrid:
            stats.update(fd_extra)
            stats["fd_grad"] = fd_grad
        stats.update(latent_extra)
        stats.update(dmd_extra)

        allreduce_grads(student, dist_info)
        grad_norm = torch.nn.utils.clip_grad_norm_(student.parameters(), args.max_grad_norm)
        warmup = int(args.lr_warmup_steps)
        lr_now = float(args.lr) * min(1.0, (step + 1) / warmup) if warmup > 0 else float(args.lr)
        for group in optimizer.param_groups:
            group["lr"] = lr_now
        optimizer.step()
        step += 1

        probe_log: Dict[str, float] = {}
        if args.probe_every and step % args.probe_every == 0 and probe_batch is not None:
            if (
                manifold is not None
                and manifold.reference is None
                and len(ref_clips) >= int(args.manifold_ref_clips)
            ):
                span = probe_horizon(args, chunk, probe_batch[0])
                floor = manifold.fit_reference(vae, [c[:, :, :span] for c in ref_clips])
                print0(f"[SelfRoll] manifold floor={floor:.1f} over {len(ref_clips)} real clips")
            with torch.autocast(device_type="cuda", dtype=dtype, enabled=torch.cuda.is_available()):
                pstats, rolled = run_probe(
                    unwrap_model(student),
                    probe_batch[0],
                    probe_batch[1],
                    args,
                    chunk,
                    probe=manifold,
                    vae=vae,
                )
            probe_log = {f"probe/{k}": v for k, v in pstats.items()}
            with torch.autocast(device_type="cuda", dtype=dtype, enabled=torch.cuda.is_available()):
                cond_parts, cond_base, cond_other = cond_sensitivity(
                    unwrap_model(student),
                    probe_batch[0],
                    probe_batch[1],
                    args,
                    chunk,
                    alt_cond=alt_cond,
                )
            probe_log.update({f"probe/{k}": v for k, v in cond_parts.items()})
            if args.image_log_every and step % args.image_log_every == 0:
                log_probe_video(run, viz_vae, rolled, probe_batch[0], step, args.video_log_fps)
                log_cond_video(
                    run, viz_vae, probe_batch[0], cond_base, cond_other, step, args.video_log_fps
                )

        if step % args.log_every == 0 or probe_log:
            metrics = {
                **{f"train/{k}": v for k, v in stats.items()},
                "train/grad_norm": float(grad_norm),
                "train/gt_history": float(cfg.history_mode == "gt"),
                **probe_log,
            }
            log_metrics(run, metrics, step)
            if args.metrics_jsonl and is_main_process():
                with open(args.metrics_jsonl, "a") as fh:
                    fh.write(json.dumps({"step": step, **{k: float(v) for k, v in metrics.items()}}) + "\n")
            probe_str = ""
            if "probe/frechet_tail" in probe_log:
                probe_str = (
                    f" fre_tail={probe_log['probe/frechet_tail']:.0f}"
                    f"/floor={probe_log['probe/frechet_floor']:.0f}"
                )
            elif probe_log:
                probe_str = f" probe_frames={probe_log['probe/probe_frames']:.0f}"
            if "probe/cond_sensitivity" in probe_log:
                probe_str += (
                    f" cond={probe_log['probe/cond_sensitivity']:.3f}"
                    f"(pose={probe_log['probe/cond_from_pose']:.4f}"
                    f",noise={probe_log['probe/cond_from_noise']:.4f})"
                )
            names = {j.name for j in judges} | {j.name for j in latent_judges}
            fd_parts = [
                f"{k[3:]}={v:.2f}"
                for k, v in stats.items()
                if k.startswith("fd_") and k[3:] in names
            ]
            gn_fd = stats.get("fd_grad_latent", stats.get("fd_grad_total", stats.get("fd_grad")))
            fd_str = (
                f" fd[{' '.join(fd_parts)}]" + (f" gn_fd={gn_fd:.4g}" if gn_fd else "")
                if fd_parts
                else ""
            )
            if "fd_grad_pixel" in stats:
                fd_str += f" gn_pix={stats['fd_grad_pixel']:.4g}"
            diag_keys = (
                ("lfd_z_head", "zH"), ("lfd_z_tail", "zT"), ("lfd_z_mix", "zM"),
                ("lfd_align_mean_tail", "alM"), ("lfd_grad_align_tail", "alG"),
                ("lfd_spread_ratio_tail", "spT"), ("diag_cos_fd_fm", "cos"),
            )
            fd_str += "".join(
                f" {short}={stats[key]:.3f}" for key, short in diag_keys if key in stats
            )
            fm_str = (
                f" loss={stats['loss']:.6f} ctx={int(stats['ctx_frames'])} "
                f"gap={stats.get('ctx_gap', float('nan')):.4f} t={stats['t_mean']:.3f}"
                if "loss" in stats
                else ""
            )
            print0(
                f"step={step}/{args.steps}{fm_str} gn={float(grad_norm):.3f}"
                f" [{cfg.history_mode}]{fd_str}{probe_str}"
            )

        if args.save_every and step % args.save_every == 0 and is_main_process():
            save_posttrain_checkpoint(
                os.fspath(out_dir / f"{CKPT_PREFIX}_{step:08d}.pt"),
                unwrap_model(student),
                optimizer,
                global_step=step,
                meta=ckpt_meta(student, args, clip_len, max_self),
                extra=moment_state(),
            )

    if is_main_process():
        save_posttrain_checkpoint(
            os.fspath(out_dir / "last.pt"),
            unwrap_model(student),
            optimizer,
            global_step=step,
            meta=ckpt_meta(student, args, clip_len, max_self),
            extra=moment_state(),
        )
    finish_wandb(run)
    cleanup_distributed(bool(dist_info["distributed"]))


if __name__ == "__main__":
    main()
