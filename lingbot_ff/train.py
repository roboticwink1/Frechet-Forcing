"""Fréchet Forcing post-training of LingBot-World 2.0 1.3B causal-fast on Sekai.

Same losses and schedule as ``wan_ff/train.py`` (and MiniWorld): per step and rank, a free
rollout of the deployed sampler from the first real block of a clip along the clip's camera
path, L_ctx (clip-centred latent FD on the last ``--grad_blocks`` blocks) and L_real (DINOv2 FD
on the frames of the last ``--decode_latents`` latents), then generative anchoring on a real
history that ends on a clean real block. The Sekai clips are as long as the longest rollout
(``prepare_sekai.py``, 79 blocks), so L_ctx is centred on the real blocks at the scored position,
as in MiniWorld (``--centre_on truth``).

Baselines on the same rollouts and step budget: ``--fm_weight 1`` alone is FM-only; with
``--anchor_t 0.3 --anchor_t_max 0.9 --no-anchor_end_on_real`` it is Resampling Forcing (history
re-rendered from a sampled noise level, not ending on real); ``--dmd_weight 1`` is DMD with the
frozen base model as real score and a critic initialised from it (self-teacher), applied to the
graded blocks of the free rollout in place of the FD terms.

Launch with torchrun, one clip per rank. Writes ``<out>/step_*.pt`` / ``last.pt`` (``generator``,
LingBot's DiT state dict) and ``resume.pt``; ``export.py`` turns a step into a LingBot checkpoint dir.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import torch
import torch.distributed as dist

from lingbot_ff import FRAMES_PER_BLOCK, use_lingbot

use_lingbot()

from miniworld.posttrain.fd_loss import fd_loss, load_judge  # noqa: E402
from miniworld.posttrain.latent_fd import latent_fd_loss, load_latent_judge  # noqa: E402
from lingbot_ff.stream import LingBotConfig, LingBotStream, image_condition, load_lingbot, plucker  # noqa: E402
from wan_ff.vae_decode import decode_frames  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, help="Directory of prepare_sekai.py clips")
    p.add_argument("--init", required=True, help="LingBot 1.3B causal-fast checkpoint directory")
    p.add_argument("--vae", required=True, help="Wan2.1_VAE.pth")
    p.add_argument("--out", required=True)
    p.add_argument("--latent_stats", default=None)
    p.add_argument("--dino_stats", default=None)
    p.add_argument("--fm_weight", type=float, default=1.0)
    p.add_argument("--ctx_weight", type=float, default=1.0)
    p.add_argument("--real_weight", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=0.99)
    p.add_argument("--warmup_batches", type=int, default=16)
    p.add_argument("--context_blocks", type=int, default=1)
    p.add_argument("--roll_blocks", type=int, default=78, help="rollout length in blocks (maximum if --roll_blocks_min)")
    p.add_argument("--roll_blocks_min", type=int, default=20)
    p.add_argument("--centre_on", choices=["truth", "self"], default="truth")
    p.add_argument("--anchor_max_blocks", type=int, default=40, help="cap on context + anchored history + window, in blocks")
    p.add_argument("--grad_blocks", type=int, default=3)
    p.add_argument("--decode_warm", type=int, default=2)
    p.add_argument("--decode_latents", type=int, default=2)
    p.add_argument("--frame_stride", type=int, default=1)
    p.add_argument("--anchor_t", type=float, default=0.7)
    p.add_argument("--anchor_rungs", default="", help="ladder rungs of the anchor loss, e.g. 3 (lowest noise); default all")
    p.add_argument("--anchor_t_max", type=float, default=None, help="sample anchor_t uniformly up to this (RF)")
    p.add_argument("--dmd_weight", type=float, default=0.0)
    p.add_argument("--dmd_t_min", type=int, default=20, help="score timestep range, of LingBot's 1000")
    p.add_argument("--dmd_t_max", type=int, default=980)
    p.add_argument("--critic_lr", type=float, default=2e-6)
    p.add_argument("--anchor_window", type=int, default=2)
    p.add_argument("--anchor_end_on_real", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--local_attn_size", type=int, default=18)
    p.add_argument("--sink_size", type=int, default=6)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--lr_warmup_steps", type=int, default=100)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--save_every", type=int, default=75)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


def setup():
    if "LOCAL_RANK" in os.environ:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        rank, world = 0, 1
    return rank, world, torch.device("cuda")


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

    from wan.modules.vae2_1 import Wan2_1_VAE

    clips = sorted(Path(args.data).glob("*.pt"))
    data_rng = random.Random(args.seed + 1000 * rank)
    hist_cap = args.anchor_max_blocks or args.context_blocks + args.roll_blocks
    need_blocks = max(args.context_blocks + args.roll_blocks if args.centre_on == "truth" else args.context_blocks,
                      hist_cap if args.fm_weight > 0 else 0)
    need = FRAMES_PER_BLOCK * need_blocks

    cfg = LingBotConfig(local_attn_size=args.local_attn_size, sink_size=args.sink_size)
    model = load_lingbot(args.init, cfg).to(device)
    model.train().requires_grad_(True)
    vae = Wan2_1_VAE(vae_pth=args.vae, device=device)
    vae.model.requires_grad_(False)
    stream = LingBotStream(model, cfg)
    if rank == 0:
        print(f"[lingbot-ff] ladder={stream.steps.tolist()} anchor rung={stream.anchor_step_index(args.anchor_t)} "
              f"{len(clips)} clips", flush=True)

    dmd = args.dmd_weight > 0
    if dmd:
        teacher = load_lingbot(args.init, cfg).to(device, torch.bfloat16).eval().requires_grad_(False)
        critic = load_lingbot(args.init, cfg).to(device)
        critic.train().requires_grad_(True)
        critic_opt = torch.optim.AdamW(critic.parameters(), lr=args.critic_lr, betas=(0.9, 0.95), weight_decay=0.0)
        real_stream, fake_stream = LingBotStream(teacher, cfg), LingBotStream(critic, cfg)

    lat_judges = [load_latent_judge(args.latent_stats, device, beta=args.beta)] if args.latent_stats else []
    pix_judges = [load_judge(args.dino_stats, device, beta=args.beta)] if args.dino_stats else []
    judges = lat_judges + pix_judges
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)

    def batch(n_latents: int):
        item = torch.load(data_rng.choice(clips))
        if item["latents"].shape[0] < max(need, n_latents):
            raise ValueError(f"clip {item['source']} is shorter than {max(need, n_latents)} latents")
        n = max(need, n_latents)
        real = item["latents"][:n].unsqueeze(0).to(device, torch.bfloat16)
        cond = {
            "context": item["prompt_embeds"].to(device, torch.bfloat16),
            "y": image_condition(item["y_head"].to(device, torch.bfloat16), n),
            "plucker": plucker(item["c2w"], item["K"].to(device), n).to(torch.bfloat16),
        }
        return real, cond

    def save(name: str, step: int, resumable: bool = False) -> None:
        if rank == 0:
            sd = {k: v.detach().to(torch.bfloat16).cpu() for k, v in model.state_dict().items()}
            torch.save({"generator": sd, "step": step, "args": vars(args)}, out / name)
            if resumable:
                state = {"generator": model.state_dict(), "optimizer": opt.state_dict(), "step": step,
                         "rng": rng.getstate(), "moments": [(j.ema.mu, j.ema.m2, j.ema.count) for j in judges]}
                torch.save(state, out / ".resume.pt")
                os.replace(out / ".resume.pt", out / "resume.pt")

    start = 0
    if args.resume and (out / "resume.pt").exists():
        state = torch.load(out / "resume.pt", map_location="cpu")
        model.load_state_dict(state["generator"])
        opt.load_state_dict(state["optimizer"])
        rng.setstate(state["rng"])
        for j, (mu, m2, count) in zip(judges, state["moments"]):
            j.ema.mu, j.ema.m2, j.ema.count = mu.to(j.ema.mu.device), m2.to(j.ema.m2.device), count
        start = state["step"]
        data_rng.seed(args.seed + 1000 * rank + start)
        del state
        if rank == 0:
            print(f"[lingbot-ff] resumed from step {start}", flush=True)

    def prefill(s: LingBotStream, hist: torch.Tensor, cond) -> int:
        s.reset(hist.shape[0], hist.dtype, hist.device)
        for i in range(0, hist.shape[1], FRAMES_PER_BLOCK):
            s.commit(hist[:, i : i + FRAMES_PER_BLOCK], cond, i)
        return hist.shape[1]

    def dmd_step(context, noise, cond):
        """DMD on the graded blocks of a free rollout; the critic takes one step on the same blocks."""
        scored = stream.rollout(context, noise, cond, grad_blocks=args.grad_blocks)
        n_x = FRAMES_PER_BLOCK * args.grad_blocks
        x = scored[:, -n_x:]
        hist = torch.cat([context, scored[:, :-n_x].detach()], dim=1)
        start = prefill(real_stream, hist, cond)
        prefill(fake_stream, hist, cond)
        lo, hi = args.dmd_t_min, args.dmd_t_max
        gen, crit, logs = [], [], {}
        for j in range(args.grad_blocks):
            s = start + j * FRAMES_PER_BLOCK
            xb = x[:, j * FRAMES_PER_BLOCK : (j + 1) * FRAMES_PER_BLOCK]
            with torch.no_grad():
                t = stream.all_t[int(torch.randint(1000 - hi, 1000 - lo, (1,)))]
                sig = stream.sigma(t)
                z = ((1 - sig) * xb.detach().float() + sig * torch.randn_like(xb, dtype=torch.float32)).to(xb.dtype)
                x0_real = real_stream._call(z, cond, t, s).float()
                x0_fake = fake_stream._call(z, cond, t, s).float()
                scale = (xb.detach().float() - x0_real).abs().mean().clamp_min(1e-6)
                g = torch.nan_to_num((x0_fake - x0_real) / scale)
            gen.append(0.5 * torch.nn.functional.mse_loss(xb.float(), (xb.float() - g).detach()))
            # critic: denoising loss on the student's block at an independent timestep
            tc = stream.all_t[int(torch.randint(1000 - hi, 1000 - lo, (1,)))]
            noisy = fake_stream._add_noise(xb.detach(), tc)
            crit.append(torch.mean((fake_stream._call(noisy, cond, tc, s).float() - xb.detach().float()) ** 2))
            real_stream.commit(xb.detach(), cond, s)
            fake_stream.commit(xb.detach(), cond, s)
            logs["dmd_t"] = float(t)
        return torch.stack(gen).mean(), torch.stack(crit).mean(), logs

    log = open(out / "metrics.jsonl", "a") if rank == 0 else None
    ctx_lat = FRAMES_PER_BLOCK * args.context_blocks
    for step in range(start, args.steps):
        n_roll = rng.randint(args.roll_blocks_min, args.roll_blocks) if args.roll_blocks_min else args.roll_blocks
        end = ctx_lat + FRAMES_PER_BLOCK * n_roll
        real, cond = batch(end)
        context = real[:, :ctx_lat]
        noise = torch.randn((1, end - ctx_lat, *real.shape[2:]), device=device, dtype=real.dtype)
        truth = real[:, end - FRAMES_PER_BLOCK * args.grad_blocks : end] if args.centre_on == "truth" else None
        stats = {}
        opt.zero_grad(set_to_none=True)

        if dmd:
            critic_opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                l_dmd, l_crit, logs = dmd_step(context, noise, cond)
            # the critic starts equal to the teacher (zero DMD gradient): it trains alone first
            if step >= args.warmup_batches:
                (args.dmd_weight * l_dmd).backward()
            l_crit.backward()
            allreduce_grads(critic, world)
            torch.nn.utils.clip_grad_norm_(critic.parameters(), args.max_grad_norm)
            critic_opt.step()
            stats.update(logs, loss_dmd=float(l_dmd.detach()), loss_critic=float(l_crit.detach()))

        if judges:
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
                    if lat_judges:
                        l_ctx, logs = latent_fd_loss(lat_judges, to_bcthw(tail), centre_on=centre)
                        total = total + args.ctx_weight * l_ctx
                        stats.update(logs)
                    if pix_judges:
                        frames = decode_frames(vae, scored, warm=args.decode_warm, n=args.decode_latents)
                        l_real, logs = fd_loss(pix_judges, frames, frame_stride=args.frame_stride)
                        total = total + args.real_weight * l_real
                        stats.update(logs)
            if not warm:
                total.backward()
            del scored, tail

        if args.fm_weight > 0:
            n_hist = rng.randint(1, hist_cap - args.anchor_window)
            a_t = rng.uniform(args.anchor_t, args.anchor_t_max) if args.anchor_t_max is not None else args.anchor_t
            with torch.autocast("cuda", dtype=torch.bfloat16):
                nxt = stream.anchored_history(real, cond, n_hist, a_t, args.anchor_end_on_real)
                l_anc = stream.anchor_loss(real, cond, nxt, args.anchor_window,
                                           [int(r) for r in args.anchor_rungs.split(",") if r.strip()])
            (args.fm_weight * l_anc).backward()
            stats["loss_anchor"] = float(l_anc.detach())
            stats["history_blocks"] = n_hist
            stats["anchor_t"] = a_t
        stats["roll_blocks"] = n_roll

        allreduce_grads(model, world)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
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
