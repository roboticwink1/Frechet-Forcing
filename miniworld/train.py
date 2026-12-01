"""MiniWorld training entry point for action- and pose-conditioned datasets."""

from __future__ import annotations

import argparse
import copy
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.distributed as dist
from einops import rearrange
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from miniworld.conditioning.actions import ConditioningConfig, build_cond_seq_for_batch
from miniworld.data.droid import LeRobotActionDataset
from miniworld.data.mix import add_mix_dataset_args, build_configured_pose_dataset
from miniworld.denoiser import DenoiserConfig, build_denoiser_from_mode
from miniworld.vae.codec import StreamingVAEDecoder, load_wan22_vae, print0, vae_decode, vae_encode


def setup_distributed() -> Dict[str, int | bool]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed:
        dist.init_process_group(backend="nccl", init_method="env://")
        torch.cuda.set_device(local_rank)
    return {"world_size": world_size, "rank": rank, "local_rank": local_rank, "distributed": distributed}


def cleanup_distributed(distributed: bool) -> None:
    if distributed and dist.is_initialized():
        dist.destroy_process_group()


def is_main_process() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def find_latest_checkpoint(output_dir: str) -> Optional[str]:
    import re

    root = Path(output_dir)
    if not root.exists():
        return None
    best_path, best_step = None, -1
    pattern = re.compile(r"epoch_(\d+)_step_(\d+)\.pt$")
    for path in root.iterdir():
        match = pattern.match(path.name)
        if match and int(match.group(2)) > best_step:
            best_path, best_step = path, int(match.group(2))
    return os.fspath(best_path) if best_path is not None else None


def update_ema(model: torch.nn.Module, ema_model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        model_state = model.state_dict()
        for key, value in ema_model.state_dict().items():
            if key in model_state and torch.is_floating_point(value):
                value.copy_(value * decay + model_state[key] * (1.0 - decay))
            elif key in model_state:
                value.copy_(model_state[key])


def build_dataset(args: argparse.Namespace, *, randomize: bool, color_aug: bool):
    num_raw_frames = 4 * (int(args.latent_frames) - 1) + 1
    if args.dataset == "droid":
        return LeRobotActionDataset(
            root=args.data_root,
            num_frames=num_raw_frames,
            frame_interval=args.frame_interval if randomize else 1,
            resize_hw=(args.resize_h, args.resize_w),
            camera_views=args.action_camera_views.split(","),
            action_keys=args.action_keys.split(","),
            action_norm="q01q99",
            randomize=randomize,
            color_aug=color_aug,
            require_success=True,
        )
    return build_configured_pose_dataset(
        args,
        num_frames=num_raw_frames,
        randomize=randomize,
        color_aug=color_aug,
    )


def resolve_conditioning(args: argparse.Namespace, dataset) -> None:
    if args.dataset == "droid":
        args.use_action_cond = True
        args.use_pose_cond = False
        args.cond_dim = 4 * int(dataset.d_action)
        args.cond_per_token = False
        print0(f"[Cond] DROID action dim={dataset.d_action}, cond_dim={args.cond_dim}")
    else:
        args.use_action_cond = False
        args.use_pose_cond = True
        args.cond_dim = 4 * 6 * 2 * int(args.pose_enc_freq)
        args.cond_per_token = True
        print0(f"[Cond] pose cond_dim={args.cond_dim}, poses_per_latent=4 dataset={args.dataset}")


def build_denoiser(args: argparse.Namespace):
    cfg_kwargs = vars(args).copy()
    cfg_kwargs.update(
        latent_size=(args.resize_h // args.spatial_downsample, args.resize_w // args.spatial_downsample),
    )
    cfg = DenoiserConfig(**cfg_kwargs)
    return build_denoiser_from_mode(cfg)


def load_pretrained(
    path: str,
    model: torch.nn.Module,
    ema_model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> tuple[int, int]:
    ckpt = torch.load(path, map_location="cpu")
    model_state = model.state_dict()
    raw_model = ckpt.get("model", ckpt.get("ema_model", {}))
    filtered = {k: v for k, v in raw_model.items() if k in model_state and model_state[k].shape == v.shape}
    info = model.load_state_dict(filtered, strict=False)
    print0(f"[Checkpoint] loaded model from {path}: {info}")

    ema_state = ema_model.state_dict()
    raw_ema = ckpt.get("ema_model", raw_model)
    filtered_ema = {k: v for k, v in raw_ema.items() if k in ema_state and ema_state[k].shape == v.shape}
    ema_model.load_state_dict(filtered_ema, strict=False)
    if optimizer is not None and "optimizer" in ckpt:
        try:
            optimizer.load_state_dict(ckpt["optimizer"])
        except ValueError:
            print0("[Checkpoint] skipped optimizer state because parameter groups changed")
    return int(ckpt.get("epoch", 0)), int(ckpt.get("global_step", 0))


def save_checkpoint(
    *,
    args: argparse.Namespace,
    model: torch.nn.Module,
    ema_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    global_step: int,
) -> None:
    if not is_main_process():
        return
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "ema_model": ema_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "meta": {
            "wm_model": args.wm_model,
            "trained_num_frames": int(args.trained_num_frames),
            "df_chunk_size": args.df_chunk_size,
            "latent_frames": args.latent_frames,
            "resize_h": int(args.resize_h),
            "resize_w": int(args.resize_w),
            "use_pose_cond": bool(args.use_pose_cond),
            "use_action_cond": bool(args.use_action_cond),
            "cond_dim": int(args.cond_dim),
            "cond_per_token": bool(args.cond_per_token),
            "timestep_baseshift": float(args.timestep_baseshift),
            "timestep_shift": float(getattr(model, "timestep_shift", -1.0)),
        },
    }
    epoch_path = output_dir / f"epoch_{epoch:04d}_step_{global_step:08d}.pt"
    torch.save(payload, epoch_path)
    torch.save(payload, output_dir / "last.pt")
    print0(f"[Checkpoint] saved {epoch_path}")


def init_wandb(args: argparse.Namespace, global_batch_size: int) -> Optional[Any]:
    if not args.wandb or not is_main_process():
        return None
    try:
        import wandb
    except ImportError:
        print0("[W&B] wandb is not installed, skipping logging (pip install wandb)")
        return None

    config = vars(args).copy()
    config["batch_size"] = global_batch_size
    config["global_batch_size"] = global_batch_size
    try:
        run = wandb.init(project=args.wandb_project, name=args.wandb_name, config=config)
        print0(f"[W&B] logging to project={args.wandb_project} name={args.wandb_name} url={getattr(run, 'url', '')}")
        return run
    except Exception as exc:  # noqa: BLE001
        print0(f"[W&B] init failed ({exc}), continuing without logging")
        return None


def resolve_stream_chunks(latent_frames: int, chunk_size: int) -> tuple[int, int]:
    window_chunks = max(1, int(latent_frames) // max(1, int(chunk_size)))
    inflight_chunks = max(1, window_chunks // 4)
    return window_chunks - inflight_chunks, inflight_chunks


def capture_fixed_inputs(
    latents: torch.Tensor,
    cond_seq: torch.Tensor,
    video_for_vae: torch.Tensor,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    fixed_latents = latents[:1].detach().clone()
    generator = torch.Generator(device=fixed_latents.device).manual_seed(seed)
    return {
        "latents": fixed_latents,
        "cond_seq": cond_seq[:1].detach().clone(),
        "video": video_for_vae[:1].detach().clone(),
        "noise": torch.randn(
            fixed_latents.shape,
            generator=generator,
            device=fixed_latents.device,
            dtype=fixed_latents.dtype,
        ),
    }


def side_by_side_uint8(gt: torch.Tensor, pred: torch.Tensor):
    frames = min(gt.shape[1], pred.shape[1])
    pair = torch.cat([gt[:, :frames], pred[:, :frames]], dim=3).permute(1, 0, 2, 3)
    return ((pair.float().clamp(-1, 1) + 1.0) * 127.5).to(torch.uint8).cpu().numpy()


def log_train_videos(
    *,
    wandb_run: Any,
    ema_denoiser: torch.nn.Module,
    vae: Any,
    args: argparse.Namespace,
    fixed: Dict[str, torch.Tensor],
    x_pred: torch.Tensor,
    video_for_vae: torch.Tensor,
    t_noise: torch.Tensor,
    global_step: int,
    dtype: torch.dtype,
) -> None:
    import wandb

    max_cache_chunks, inflight_chunks = resolve_stream_chunks(args.latent_frames, args.df_chunk_size)
    autocast = torch.autocast(
        device_type="cuda",
        dtype=dtype,
        enabled=args.mixed_precision == "bf16" and torch.cuda.is_available(),
    )
    with torch.no_grad(), autocast:
        recon = side_by_side_uint8(video_for_vae[0], vae_decode(vae, x_pred[:1].float())[0])
        ema_denoiser.eval()
        _, generated_rgb = ema_denoiser.generate_eval_latents_streaming(
            fixed["latents"],
            fixed["cond_seq"],
            total_len=args.latent_frames,
            history_len=1,
            max_cache_chunks=max_cache_chunks,
            inflight_chunks=inflight_chunks,
            sink_frames=1 if max_cache_chunks > 0 else 0,
            noise=fixed["noise"],
            stream_decoder=StreamingVAEDecoder(vae),
        )
        generated = side_by_side_uint8(fixed["video"][0], generated_rgb[0])

    wandb_run.log(
        {
            "train/recon_video": wandb.Video(
                recon, fps=args.video_log_fps, format="mp4", caption=f"t={float(t_noise[0]):.4f}"
            ),
            "train/gen_video": wandb.Video(
                generated, fps=args.video_log_fps, format="mp4", caption=f"step={global_step}"
            ),
        },
        step=global_step,
    )


def build_optimizer(args: argparse.Namespace, model: torch.nn.Module) -> torch.optim.Optimizer:
    if args.use_muon:
        from miniworld.muon import MuonWithAuxAdam, get_muon_param_groups

        return MuonWithAuxAdam(get_muon_param_groups(model, weight_decay=args.weight_decay, lr=args.lr))
    return torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Train MiniWorld")
    parser.add_argument("--dataset", choices=["droid", "re10k", "sekai", "mix"], required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--pose_dir", default=None)
    parser.add_argument("--dataset_filter_cache_dir", default=None)
    add_mix_dataset_args(parser)
    parser.add_argument("--resize_h", type=int, default=240)
    parser.add_argument("--resize_w", type=int, default=320)
    parser.add_argument("--frame_interval", type=int, default=1)

    parser.add_argument("--action_camera_views", default="exterior_image_1_left")
    parser.add_argument("--action_keys", default="cartesian_position,gripper_position")
    parser.add_argument("--pose_enc_freq", type=int, default=15)

    parser.add_argument("--wm_model", choices=["B", "L", "0.5B", "1B", "3B"], default="1B")
    parser.add_argument("--wm_mlp_ratio", type=float, default=4.0)
    parser.add_argument("--wm_use_qknorm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--wm_use_checkpoint", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--wm_adaln_mode", dest="adaln_mode", choices=["adaln_lora"], default="adaln_lora")
    parser.add_argument("--wm_cond_dropout_prob", dest="cond_dropout_prob", type=float, default=0.1)

    parser.add_argument("--vae_checkpoint", required=True)
    parser.add_argument("--latent_channels", type=int, default=48)
    parser.add_argument("--spatial_downsample", type=int, default=16)

    parser.add_argument("--latent_frames", type=int, default=32)
    parser.add_argument("--trained_num_frames", type=int, default=0)
    parser.add_argument("--history_len", type=int, default=1)
    parser.add_argument("--df_chunk_size", type=int, default=2)
    parser.add_argument("--df_ardiff_step", type=int, default=1)
    parser.add_argument("--num_sampling_steps", type=int, default=8)
    parser.add_argument("--timestep_baseshift", type=float, default=2.667)
    parser.add_argument("--timestep_shift", type=float, default=-1.0)

    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--prefetch_factor", type=int, default=2)
    parser.add_argument("--max_epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--ema_decay", type=float, default=0.9999)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--mixed_precision", choices=["no", "bf16"], default="bf16")
    parser.add_argument("--use_muon", action="store_true")

    parser.add_argument("--output_dir", default="outputs/miniworld")
    parser.add_argument("--save_every_epoch", type=int, default=1)
    parser.add_argument("--save_every_steps", "--save_every", dest="save_every_steps", type=int, default=0)
    parser.add_argument("--load_pretrained", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--max_train_steps", "--max_steps", dest="max_train_steps", type=int, default=0)

    parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--wandb_project", default="miniworld")
    parser.add_argument("--wandb_name", default=None)
    parser.add_argument("--image_log_every", type=int, default=1000)
    parser.add_argument("--video_log_fps", type=int, default=8)
    args = parser.parse_args()
    if args.resize_h % args.spatial_downsample or args.resize_w % args.spatial_downsample:
        raise ValueError(
            f"resize {args.resize_h}x{args.resize_w} must be divisible by "
            f"spatial_downsample={args.spatial_downsample}"
        )
    if args.trained_num_frames <= 0:
        args.trained_num_frames = int(args.latent_frames)
    if args.trained_num_frames < args.latent_frames:
        raise ValueError(
            f"trained_num_frames={args.trained_num_frames} < latent_frames={args.latent_frames}"
        )
    if args.wandb_name is None:
        out_dir = Path(args.output_dir).resolve()
        args.wandb_name = f"{out_dir.parent.name}_{out_dir.name}" if out_dir.parent.name else out_dir.name
    return args


def main() -> None:
    args = parse_args()
    dist_info = setup_distributed()
    device = torch.device(f"cuda:{dist_info['local_rank']}" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    wandb_run = None

    try:
        dataset = build_dataset(args, randomize=True, color_aug=True)
        resolve_conditioning(args, dataset)
        sampler = DistributedSampler(dataset, shuffle=True, drop_last=True) if dist_info["distributed"] else None
        dataloader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=sampler is None,
            sampler=sampler,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=args.num_workers > 0,
            prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
            drop_last=True,
        )

        vae = load_wan22_vae(args)
        denoiser = build_denoiser(args).to(device)
        print0(
            f"[MiniWorld] trainable params={sum(p.numel() for p in denoiser.parameters() if p.requires_grad):,} "
            f"rgb={args.resize_h}x{args.resize_w} "
            f"latent={args.resize_h // args.spatial_downsample}x{args.resize_w // args.spatial_downsample} "
            f"window={args.latent_frames} rope={args.trained_num_frames}"
        )

        if dist_info["distributed"]:
            denoiser = DDP(denoiser, device_ids=[dist_info["local_rank"]], output_device=dist_info["local_rank"])
        target = denoiser.module if hasattr(denoiser, "module") else denoiser
        ema_denoiser = copy.deepcopy(target).requires_grad_(False)
        optimizer = build_optimizer(args, denoiser)
        global_batch_size = args.batch_size * int(dist_info["world_size"])
        wandb_run = init_wandb(args, global_batch_size)

        start_epoch, global_step = 0, 0
        if args.load_pretrained:
            load_pretrained(args.load_pretrained, target, ema_denoiser)
            start_epoch, global_step = 0, 0
        elif args.resume:
            latest = find_latest_checkpoint(args.output_dir)
            if latest:
                start_epoch, global_step = load_pretrained(latest, target, ema_denoiser, optimizer)

        dtype = torch.bfloat16 if args.mixed_precision == "bf16" else torch.float32
        last_log_time, last_log_step = time.time(), global_step
        source_counts: Dict[str, int] = {}
        mix_names = list(getattr(dataset, "names", []))
        fixed_inputs: Optional[Dict[str, torch.Tensor]] = None
        for epoch in range(start_epoch, args.max_epochs):
            if sampler is not None:
                sampler.set_epoch(epoch)
            denoiser.train()
            for step, batch in enumerate(dataloader):
                videos = batch["videos"].to(device, non_blocking=True)
                poses = batch.get("poses")
                actions = batch.get("actions")
                if poses is not None:
                    poses = poses.to(device, non_blocking=True)
                if actions is not None:
                    actions = actions.to(device, non_blocking=True)
                source_ids = batch.get("source_id")
                if source_ids is not None and mix_names:
                    for sid in source_ids.reshape(-1).tolist():
                        name = mix_names[int(sid)] if 0 <= int(sid) < len(mix_names) else str(int(sid))
                        source_counts[name] = source_counts.get(name, 0) + 1

                with torch.no_grad(), torch.autocast(device_type="cuda", dtype=dtype, enabled=args.mixed_precision == "bf16" and torch.cuda.is_available()):
                    video_for_vae = rearrange(videos, "b t h w c -> b c t h w").contiguous()
                    latents = vae_encode(vae, video_for_vae)
                    _, _, t_latent, h_lat, w_lat = latents.shape
                    cond_cfg = ConditioningConfig(
                        use_pose_cond=args.use_pose_cond,
                        use_action_cond=args.use_action_cond,
                        pose_enc_freq=args.pose_enc_freq,
                    )
                    cond_seq = build_cond_seq_for_batch(
                        cfg=cond_cfg,
                        poses=poses,
                        actions=actions,
                        t_latent=t_latent,
                        h_lat=h_lat,
                        w_lat=w_lat,
                    )

                log_videos = args.wandb and args.image_log_every > 0 and (global_step + 1) % args.image_log_every == 0

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=dtype, enabled=args.mixed_precision == "bf16" and torch.cuda.is_available()):
                    outputs = denoiser(latents, cond_seq, history_len=args.history_len, return_pred=log_videos)
                loss, x_pred, t_noise = outputs if log_videos else (outputs, None, None)
                loss.backward()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(denoiser.parameters(), args.grad_clip)
                optimizer.step()
                update_ema(target, ema_denoiser, args.ema_decay)
                global_step += 1

                if global_step % args.log_every == 0:
                    now = time.time()
                    steps_per_sec = (global_step - last_log_step) / max(now - last_log_time, 1e-6)
                    last_log_time, last_log_step = now, global_step
                    loss_value = float(loss.detach())
                    current_lr = float(optimizer.param_groups[0]["lr"])
                    print0(
                        f"[Train] epoch={epoch} step={step} global_step={global_step} "
                        f"loss={loss_value:.6f} lr={current_lr:.2e} speed={steps_per_sec:.2f} step/s"
                    )
                    if wandb_run is not None:
                        payload = {
                            "train/loss": loss_value,
                            "train/lr": current_lr,
                            "train/step_per_sec": steps_per_sec,
                            "train/sample_per_sec": steps_per_sec * global_batch_size,
                            "epoch": int(epoch),
                        }
                        total_src = sum(source_counts.values())
                        if total_src > 0:
                            for name, count in source_counts.items():
                                payload[f"train/mix_frac_{name}"] = count / total_src
                        wandb_run.log(payload, step=global_step)

                if log_videos and wandb_run is not None:
                    if fixed_inputs is None:
                        fixed_inputs = capture_fixed_inputs(latents, cond_seq, video_for_vae)
                    try:
                        log_train_videos(
                            wandb_run=wandb_run,
                            ema_denoiser=ema_denoiser,
                            vae=vae,
                            args=args,
                            fixed=fixed_inputs,
                            x_pred=x_pred,
                            video_for_vae=video_for_vae,
                            t_noise=t_noise,
                            global_step=global_step,
                            dtype=dtype,
                        )
                    except Exception as exc:  # noqa: BLE001
                        print0(f"[W&B] video logging failed at step {global_step} ({exc})")
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                if args.save_every_steps > 0 and global_step % args.save_every_steps == 0:
                    save_checkpoint(
                        args=args,
                        model=target,
                        ema_model=ema_denoiser,
                        optimizer=optimizer,
                        epoch=epoch + 1,
                        global_step=global_step,
                    )

                if args.max_train_steps > 0 and global_step >= args.max_train_steps:
                    save_checkpoint(
                        args=args,
                        model=target,
                        ema_model=ema_denoiser,
                        optimizer=optimizer,
                        epoch=epoch + 1,
                        global_step=global_step,
                    )
                    return

            if (epoch + 1) % args.save_every_epoch == 0:
                save_checkpoint(
                    args=args,
                    model=target,
                    ema_model=ema_denoiser,
                    optimizer=optimizer,
                    epoch=epoch + 1,
                    global_step=global_step,
                )
    finally:
        if wandb_run is not None:
            wandb_run.finish()
        cleanup_distributed(bool(dist_info["distributed"]))


if __name__ == "__main__":
    main()
