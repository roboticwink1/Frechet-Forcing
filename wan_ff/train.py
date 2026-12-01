"""Fréchet Forcing post-training of Self Forcing (Wan2.1-T2V-1.3B).

Each step on every rank:
  1. free rollout of the deployed sampler from the first real block of a clip for
     ``--roll_blocks`` blocks, gradients through the final step of the last ``--grad_blocks``;
     L_ctx = clip-centred latent FD on those blocks, L_real = DINOv2 FD on the frames of the
     last ``--decode_latents`` latents (decoder warmed on ``--decode_warm`` latents, see vae_decode);
  2. generative anchoring: history of c ~ U[1, max] real blocks re-rendered from ``--anchor_t``
     and ending on the clean real block, then the denoising loss on ``--anchor_window`` blocks.
The FD machinery (running moments, self-normalisation, all-gather) is shared with MiniWorld.

Deviations from the MiniWorld recipe, forced by memory on shared 141 GB GPUs; report them as
such, never as the paper's recipe:
  * clips per step = ranks x ``--batch_size``; with 4 GPUs x 1 this is 4, not 8, so the FD
    batch moments come from 4 clips (use 4 x 2 when the GPUs are free enough);
  * L_real decodes ``--decode_latents`` (default 1, i.e. 4 frames) with gradients instead of
    D = 4 chunks, and the latent term scores ``--grad_blocks`` blocks;
  * the cached OpenVid clips hold 42 latents (~10 s). Rollouts longer than that (v2:
    ``--roll_blocks_min/--roll_blocks``, to reach the horizons where Self Forcing drifts) have
    no real blocks at the scored position, so L_ctx is centred on the scored blocks themselves
    (``--centre_on self``) and the anchored history is capped at the clip (``--anchor_max_blocks``).

Launch with torchrun; ``--batch_size`` clips per rank. Writes ``<out>/last.pt`` with
``generator`` / ``generator_ema`` keys so LongLive's inference script can load it.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import torch
import torch.distributed as dist

import wan_ff  # noqa: F401  (sets up the LongLive import path)
from miniworld.posttrain.fd_loss import fd_loss, load_judge
from miniworld.posttrain.latent_fd import latent_fd_loss, load_latent_judge
from utils.wan_wrapper import WanDiffusionWrapper, WanTextEncoder, WanVAEWrapper
from wan_ff import FRAMES_PER_BLOCK
from wan_ff.rollout import StreamConfig, WanStream
from wan_ff.vae_decode import decode_frames


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, help="Directory of cached clips (prepare_openvid.py train split)")
    p.add_argument("--init", required=True, help="Self Forcing checkpoint")
    p.add_argument("--out", required=True)
    p.add_argument("--latent_stats", default=None)
    p.add_argument("--dino_stats", default=None)
    p.add_argument("--fm_weight", type=float, default=1.0)
    p.add_argument("--ctx_weight", type=float, default=1.0)
    p.add_argument("--real_weight", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=0.99)
    p.add_argument("--warmup_batches", type=int, default=16)
    p.add_argument("--fd_ramp_steps", type=int, default=0,
                   help="after the warm-up, ramp the FD weights linearly over this many steps (MiniWorld: 200)")
    p.add_argument("--context_blocks", type=int, default=1)
    p.add_argument("--roll_blocks", type=int, default=13, help="rollout length in blocks (maximum if --roll_blocks_min)")
    p.add_argument("--roll_blocks_min", type=int, default=0, help="if set, rollout length ~ U[min, roll_blocks] per step")
    p.add_argument("--centre_on", choices=["truth", "self"], default="truth",
                   help="clip-centring of L_ctx: the real blocks at the same position (needs clips as long as the "
                        "rollout) or the scored rollout blocks themselves (detached), for rollouts longer than the clips")
    p.add_argument("--anchor_max_blocks", type=int, default=0,
                   help="cap on context + anchored history + window, in blocks (default context + roll_blocks)")
    p.add_argument("--grad_blocks", type=int, default=2)
    p.add_argument("--decode_warm", type=int, default=2, help="latents decoded without gradients to warm the VAE cache")
    p.add_argument("--decode_latents", type=int, default=1, help="latents decoded with gradients for L_real")
    p.add_argument("--frame_stride", type=int, default=1)
    p.add_argument("--anchor_t", type=float, default=0.7)
    p.add_argument("--anchor_window", type=int, default=2)
    p.add_argument("--anchor_end_on_real", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--local_attn_size", type=int, default=12)
    p.add_argument("--sink_size", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--steps", type=int, default=225)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--lr_warmup_steps", type=int, default=100)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--save_every", type=int, default=75)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True,
                   help="continue from <out>/resume.pt (fp32 weights, optimizer, FD moments), written with each step_*.pt")
    return p.parse_args()


def setup():
    if "LOCAL_RANK" in os.environ:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        rank, world = 0, 1
    return rank, world, torch.device("cuda")


def load_generator(path: str, args) -> WanDiffusionWrapper:
    gen = WanDiffusionWrapper(
        model_name="Wan2.1-T2V-1.3B", timestep_shift=5.0, is_causal=True,
        local_attn_size=args.local_attn_size, sink_size=args.sink_size, use_infinite_attention=True,
    )
    blob = torch.load(path, map_location="cpu")
    sd = blob.get("generator_ema") or blob.get("generator") or blob.get("model")
    sd = {k.replace("_fsdp_wrapped_module.", ""): v for k, v in sd.items()}
    missing, unexpected = gen.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing={missing[:4]} unexpected={unexpected[:4]}")
    return gen


def allreduce_grads(model, world: int) -> None:
    if world == 1:
        return
    for p in model.parameters():
        if p.grad is not None:
            dist.all_reduce(p.grad)
            p.grad.div_(world)




def to_bcthw(x: torch.Tensor) -> torch.Tensor:
    return x.permute(0, 2, 1, 3, 4)


def main() -> None:
    args = parse_args()
    rank, world, device = setup()
    torch.manual_seed(args.seed + rank)
    rng = random.Random(args.seed)  # shared across ranks: same block counts everywhere
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    clips = sorted(Path(args.data).glob("*.pt"))
    data_rng = random.Random(args.seed + 1000 * rank)
    hist_cap = args.anchor_max_blocks or args.context_blocks + args.roll_blocks
    need_blocks = max(args.context_blocks, hist_cap if args.fm_weight > 0 else 0)
    if args.centre_on == "truth":
        need_blocks = max(need_blocks, args.context_blocks + args.roll_blocks)
    need = FRAMES_PER_BLOCK * need_blocks

    gen = load_generator(args.init, args).to(device)
    gen.train().requires_grad_(True)
    text = None  # loaded only for clips cached without prompt_embeds
    vae = WanVAEWrapper().to(device, torch.bfloat16).eval().requires_grad_(False)
    stream = WanStream(gen, StreamConfig(local_attn_size=args.local_attn_size, sink_size=args.sink_size))
    if rank == 0:
        print(f"[wan-ff] ladder={stream.steps.tolist()} anchor rung={stream.anchor_step_index(args.anchor_t)}", flush=True)

    lat_judges = [load_latent_judge(args.latent_stats, device, beta=args.beta)] if args.latent_stats else []
    pix_judges = [load_judge(args.dino_stats, device, beta=args.beta)] if args.dino_stats else []
    opt = torch.optim.AdamW(gen.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)

    def batch():
        nonlocal text
        items = [torch.load(data_rng.choice(clips)) for _ in range(args.batch_size)]
        if any(it["latents"].shape[0] < need for it in items):
            raise ValueError(f"clips are shorter than {need} latents: lower --roll_blocks / --anchor_max_blocks or use --centre_on self")
        lat = torch.stack([it["latents"][:need] for it in items]).to(device, torch.bfloat16)
        if all("prompt_embeds" in it for it in items):
            emb = torch.zeros(len(items), 512, items[0]["prompt_embeds"].shape[-1], device=device)
            for i, it in enumerate(items):
                emb[i, : it["prompt_embeds"].shape[0]] = it["prompt_embeds"].to(device)
        else:
            if text is None:
                text = WanTextEncoder().to(device, torch.bfloat16).eval().requires_grad_(False)
            with torch.no_grad():
                emb = text([it["caption"] for it in items])["prompt_embeds"]
        return lat, {"prompt_embeds": emb.to(torch.bfloat16)}

    judges = lat_judges + pix_judges

    def save(name: str, step: int, resumable: bool = False) -> None:
        if rank == 0:
            sd = {k: v.detach().to(torch.bfloat16).cpu() for k, v in gen.state_dict().items()}
            torch.save({"generator": sd, "generator_ema": sd, "step": step, "args": vars(args)}, out / name)
            if resumable:  # the FD moments are identical on all ranks (gathered features)
                state = {"generator": gen.state_dict(), "optimizer": opt.state_dict(), "step": step, "rng": rng.getstate(),
                         "moments": [(j.ema.mu, j.ema.m2, j.ema.count) for j in judges]}
                torch.save(state, out / ".resume.pt")
                os.replace(out / ".resume.pt", out / "resume.pt")

    start = 0
    if args.resume and (out / "resume.pt").exists():
        state = torch.load(out / "resume.pt", map_location="cpu")
        gen.load_state_dict(state["generator"])
        opt.load_state_dict(state["optimizer"])
        rng.setstate(state["rng"])
        for j, (mu, m2, count) in zip(judges, state["moments"]):
            j.ema.mu, j.ema.m2, j.ema.count = mu.to(j.ema.mu.device), m2.to(j.ema.m2.device), count
        start = state["step"]
        data_rng.seed(args.seed + 1000 * rank + start)
        del state
        if rank == 0:
            print(f"[wan-ff] resumed from step {start}", flush=True)

    log = open(out / "metrics.jsonl", "a") if rank == 0 else None
    ctx_lat = FRAMES_PER_BLOCK * args.context_blocks
    for step in range(start, args.steps):
        real, cond = batch()
        context = real[:, :ctx_lat]
        n_roll = rng.randint(args.roll_blocks_min, args.roll_blocks) if args.roll_blocks_min else args.roll_blocks
        end = ctx_lat + FRAMES_PER_BLOCK * n_roll
        noise = torch.randn((real.shape[0], end - ctx_lat, *real.shape[2:]), device=device, dtype=real.dtype)
        truth = real[:, end - FRAMES_PER_BLOCK * args.grad_blocks : end] if args.centre_on == "truth" else None
        stats = {}
        opt.zero_grad(set_to_none=True)

        if lat_judges or pix_judges:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                warm = step < args.warmup_batches
                scored = stream.rollout(context, noise, cond, grad_blocks=0 if warm else args.grad_blocks)
                tail = scored[:, -FRAMES_PER_BLOCK * args.grad_blocks :]
                centre = to_bcthw(truth if truth is not None else tail.detach())
                if warm:
                    with torch.no_grad():
                        for j in lat_judges:
                            j.ema.warm_start(j.features(to_bcthw(tail), centre_on=centre))
                        if pix_judges:
                            frames = decode_frames(vae, scored, warm=args.decode_warm, n=args.decode_latents)
                            for j in pix_judges:
                                j.ema.warm_start(j.scored_features(frames[:: args.frame_stride]))
                else:
                    total = torch.zeros((), device=device)
                    ramp = min(1.0, (step - args.warmup_batches + 1) / args.fd_ramp_steps) if args.fd_ramp_steps else 1.0
                    if lat_judges:
                        l_ctx, logs = latent_fd_loss(lat_judges, to_bcthw(tail), centre_on=centre)
                        total = total + ramp * args.ctx_weight * l_ctx
                        stats.update(logs)
                    if pix_judges:
                        frames = decode_frames(vae, scored, warm=args.decode_warm, n=args.decode_latents)
                        l_real, logs = fd_loss(pix_judges, frames, frame_stride=args.frame_stride)
                        total = total + ramp * args.real_weight * l_real
                        stats.update(logs)
            if not warm:
                total.backward()
            del scored, tail

        if args.fm_weight > 0:
            max_hist = hist_cap - args.anchor_window
            n_hist = rng.randint(1, max_hist)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                start = stream.anchored_history(real, cond, n_hist, args.anchor_t, args.anchor_end_on_real)
                l_anc = stream.anchor_loss(real, cond, start, args.anchor_window)
            (args.fm_weight * l_anc).backward()
            stats["loss_anchor"] = float(l_anc.detach())
            stats["history_blocks"] = n_hist
        stats["roll_blocks"] = n_roll

        allreduce_grads(gen, world)
        gn = torch.nn.utils.clip_grad_norm_(gen.parameters(), args.max_grad_norm)
        lr = args.lr * min(1.0, (step + 1) / max(args.lr_warmup_steps, 1))
        for g in opt.param_groups:
            g["lr"] = lr
        opt.step()

        if rank == 0:
            rec = {"step": step + 1, "grad_norm": float(gn), "lr": lr, **{k: float(v) for k, v in stats.items()}}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
        if args.save_every and (step + 1) % args.save_every == 0:
            save(f"step_{step + 1:05d}.pt", step + 1, resumable=True)
    save("last.pt", args.steps)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
