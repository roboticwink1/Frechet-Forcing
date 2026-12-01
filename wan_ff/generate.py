"""Resumable, seed-paired text-to-video generation with the LongLive streaming sampler.

Same pipeline as LongLive's ``inference.py`` (local attention, sink, block-relative RoPE), but
prompt ``i`` always gets the noise of ``torch.Generator().manual_seed(seed + i)`` whatever the
number of GPUs, so every method built on this sampler is compared on identical noise, and
finished videos are skipped, so a run can be paused and resumed. Before generating a prompt a
worker claims it with an exclusive lock file holding its pid, so any number of workers on any
GPUs (e.g. started opportunistically when a GPU frees up) share one output directory without
duplicating work; claims of dead workers are taken over.

Usage (one process per GPU): python -m torch.distributed.run --nproc_per_node=N -m wan_ff.generate
    --config <LongLive-style yaml> --prompts <txt> --out <dir>
Writes ``<out>/<i:03d>.mp4`` (16 fps, H.264 crf 10).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
from omegaconf import OmegaConf

import wan_ff  # noqa: F401  (sets up the LongLive import path)
from miniworld.eval.dover import write_mp4
from pipeline import CausalInferencePipeline


def load_weights(pipe, cfg) -> None:
    blob = torch.load(cfg.generator_ckpt, map_location="cpu")
    key = "generator_ema" if cfg.use_ema and "generator_ema" in blob else "generator" if "generator" in blob else "model"
    sd = {k.replace("_fsdp_wrapped_module.", ""): v for k, v in blob[key].items()}
    missing, unexpected = pipe.generator.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"{cfg.generator_ckpt}: missing={missing[:4]} unexpected={unexpected[:4]}")
    if cfg.get("lora_ckpt"):
        import peft
        from utils.lora_utils import configure_lora_for_model

        pipe.generator.model = configure_lora_for_model(
            pipe.generator.model, model_name="generator", lora_config=cfg.adapter, is_main_process=False
        )
        lora = torch.load(cfg.lora_ckpt, map_location="cpu")
        peft.set_peft_model_state_dict(pipe.generator.model, lora.get("generator_lora", lora))


def claim(out: Path, i: int) -> bool:
    """Atomically claim prompt ``i``; reclaim it if the previous owner is dead."""
    lock = out / f".{i:03d}.claim"
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{os.uname().nodename}:{os.getpid()}".encode())
            os.close(fd)
            return True
        except FileExistsError:
            try:
                host, pid = lock.read_text().split(":")
                if host == os.uname().nodename and not os.path.exists(f"/proc/{pid}"):
                    lock.unlink()  # stale claim of a killed worker
                    continue
            except (OSError, ValueError):
                pass
            return False
    return False


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--prompts", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    device = torch.device("cuda")
    cfg = OmegaConf.load(args.config)
    cfg.distributed = False
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    prompts = [l.rstrip("\n") for l in open(args.prompts) if l.strip()]
    todo = [i for i in range(len(prompts)) if i % world == rank and not (out / f"{i:03d}.mp4").exists()]
    if not todo:
        return

    pipe = CausalInferencePipeline(cfg, device=device)
    load_weights(pipe, cfg)
    pipe = pipe.to(dtype=torch.bfloat16)
    pipe.text_encoder.to(device)
    pipe.generator.to(device)
    pipe.vae.to(device)
    shape = [1, int(cfg.num_output_frames), 16, 60, 104]
    for i in todo:
        if (out / f"{i:03d}.mp4").exists() or not claim(out, i):
            continue
        noise = torch.randn(shape, generator=torch.Generator().manual_seed(args.seed + i)).to(device, torch.bfloat16)
        video = pipe.inference(noise=noise, text_prompts=[prompts[i]], return_latents=False, low_memory=False)
        pipe.vae.model.clear_cache()
        frames = (video[0].permute(0, 2, 3, 1).float().clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
        tmp = out / f".{i:03d}.mp4"
        write_mp4(tmp, frames, 16, crf=10, pix_fmt="yuv420p")  # visually lossless, ~10x smaller than crf 4
        tmp.rename(out / f"{i:03d}.mp4")
        (out / f".{i:03d}.claim").unlink(missing_ok=True)
        print(f"[gen] rank {rank}: prompt {i} -> {len(frames)} frames", flush=True)


if __name__ == "__main__":
    main()
