"""Fréchet Forcing post-training of Ctrl-World on DROID.

Same losses and schedule as ``lingbot_ff/train.py`` (and MiniWorld), on Ctrl-World's deployed
rollout: per step and rank, a free rollout from one real frame of a training episode following
its recorded end-effector states (replayed forwards and backwards past the episode's end, as in
the evaluation), then
* L_ctx: clip-centred latent FD on the new frames of the last ``--grad_calls`` calls, with the
  three views' SVD latents as 12 channels, centred on the real frames at the same positions;
* L_real: DINOv2 FD on those frames decoded by SVD's temporal decoder (each frame of each view
  is one sample); with three ``--dino_stats`` files, one FD per view against that view's
  statistics, each weighted 1/3;
* L_anc (generative anchoring): a real history re-rendered by the model from noise level
  ``--anchor_t`` (rectified-flow time, i.e. the same signal-to-noise ratio as on the other
  models), ending on a clean real frame, then Ctrl-World's own denoising loss on the next real
  frames given that history.
Gradients flow through the last sampler step of the graded calls only. The training rollout
uses ``--roll_steps`` Euler steps of the deployed 50-step Karras schedule family (10 by
default, ~5x cheaper; the evaluation samples with 50).

Baselines on the same rollouts and step budget: ``--fm_weight 1`` without FD statistics is
FM-only (anchoring alone); ``--anchor_t 0.3 --anchor_t_max 0.9 --no-anchor_end_on_real`` is
Resampling Forcing.

Launch with torchrun, one episode per rank. Writes ``<out>/step_*.pt`` / ``last.pt``
(``generator``: the UNet and action encoder) and ``resume.pt``; ``gen_droid.py --ckpt`` reads a
step directly.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import einops
import numpy as np
import torch
import torch.distributed as dist

from ctrlworld_ff import HISTORY_IDX, NUM_FRAMES, NUM_HISTORY, VIEW_NAMES
from ctrlworld_ff.rollout import CtrlWorldPaths, CtrlWorldRunner, load_ctrlworld
from ctrlworld_ff.sampler import CtrlWorldSampler, anchor_sigma
from miniworld.data.droid import pingpong_index
from miniworld.posttrain.fd_loss import fd_loss, load_judge
from miniworld.posttrain.latent_fd import latent_fd_loss, load_latent_judge

STEP = NUM_FRAMES - 1  # new frames per call


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="Directory of prepare_droid.py episodes")
    p.add_argument("--init", default=None, help="Ctrl-World checkpoint (default: the released one)")
    p.add_argument("--out", required=True)
    p.add_argument("--latent_stats", default=None)
    p.add_argument("--dino_stats", nargs="+", default=None, help="one file (all views) or one per view, in VIEWS order")
    p.add_argument("--fm_weight", type=float, default=1.0)
    p.add_argument("--ctx_weight", type=float, default=1.0)
    p.add_argument("--real_weight", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=0.99)
    p.add_argument("--warmup_batches", type=int, default=16)
    p.add_argument("--roll_calls", type=int, default=40, help="rollout length in calls (maximum if --roll_calls_min)")
    p.add_argument("--roll_calls_min", type=int, default=10)
    p.add_argument("--roll_steps", type=int, default=10, help="sampler steps of the training rollout")
    p.add_argument("--grad_calls", type=int, default=1)
    p.add_argument("--anchor_t", type=float, default=0.7)
    p.add_argument("--anchor_t_max", type=float, default=None, help="sample anchor_t uniformly up to this (RF)")
    p.add_argument("--anchor_end_on_real", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--anchor_calls", type=int, default=8, help="maximum re-rendered history, in calls")
    p.add_argument("--steps", type=int, default=300)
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


def allreduce_grads(params, world: int) -> None:
    if world == 1:
        return
    for p in params:
        if p.grad is not None:
            dist.all_reduce(p.grad)
            p.grad.div_(world)


def views_as_channels(lat: torch.Tensor) -> torch.Tensor:
    """Stacked latents (B, T, 4, 72, 40) -> (B, 12, T, 24, 40), the layout of the L_ctx statistics."""
    return einops.rearrange(lat, "b t c (v h) w -> b (v c) t h w", v=3)


def decode_views(vae, lat: torch.Tensor, scaling: float) -> torch.Tensor:
    """Stacked latents (T, 4, 72, 40) -> per-view frames (3T, 3, 192, 320) in [0, 1], differentiable."""
    x = vae.decode((lat / scaling).to(vae.dtype), num_frames=lat.shape[0]).sample.float()
    x = ((x + 1) * 0.5).clamp(0, 1)
    return einops.rearrange(x, "t c (v h) w -> (v t) c h w", v=3)


def main() -> None:
    args = parse_args()
    rank, world, device = setup()
    torch.manual_seed(args.seed + rank)
    rng = random.Random(args.seed)  # shared across ranks: same rollout lengths everywhere
    data_rng = random.Random(args.seed + 1000 * rank)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    paths = CtrlWorldPaths(ckpt=args.init or CtrlWorldPaths.base)
    model, margs = load_ctrlworld(paths, device, dtype=torch.float32, steps=args.roll_steps)
    model.unet.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    runner = CtrlWorldRunner(model, margs, paths.stat)
    sampler = CtrlWorldSampler(model)
    vae, scaling = model.pipeline.vae, sampler.scaling
    episodes = sorted(Path(args.data).glob("ep*.pt"))
    if rank == 0:
        print(f"[ctrlworld-ff] {len(episodes)} episodes, {sum(p.numel() for p in trainable) / 1e9:.2f}B trainable, "
              f"anchor sigma {anchor_sigma(args.anchor_t):.2f}", flush=True)

    lat_judges = [load_latent_judge(args.latent_stats, device, beta=args.beta)] if args.latent_stats else []
    pix_judges = [load_judge(path, device, beta=args.beta, weight=1 / len(args.dino_stats)) for path in args.dino_stats or []]
    if len(pix_judges) > 1:
        if len(pix_judges) != len(VIEW_NAMES):
            raise ValueError(f"--dino_stats takes one file or {len(VIEW_NAMES)} (one per view)")
        for j, name in zip(pix_judges, VIEW_NAMES):
            j.name = f"{j.name}_{name}"
    judges = lat_judges + pix_judges
    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)

    def episode():
        item = torch.load(data_rng.choice(episodes))
        return item["latents"].to(device, torch.float32), item["states"].numpy(), item["text"]

    def tokens(states: np.ndarray, text: str) -> torch.Tensor:
        s = torch.tensor(runner.normalise(states), dtype=torch.float32, device=device)[None]
        return sampler.token(s, [text])

    def call_inputs(buf, buf_states, future_states, text):
        history = torch.stack([buf[j] for j in HISTORY_IDX])[None]
        states = np.concatenate([np.concatenate([buf_states[j] for j in HISTORY_IDX]), future_states])
        return history, buf[-1][None], tokens(states, text)

    def rollout(lat, states, text, index, n_calls: int, grad_calls: int, grad: bool = True):
        """Free rollout along ``index`` (5 Hz frames of the episode); returns the new frames of the
        last ``grad_calls`` calls, with gradients through their last sampler step if ``grad``."""
        buf = [lat[index[0]]] * (NUM_HISTORY * 4)
        buf_states = [states[index[:1]]] * (NUM_HISTORY * 4)
        graded = []
        for i in range(n_calls):
            fut = index[i * STEP : i * STEP + NUM_FRAMES]
            history, current, tok = call_inputs(buf, buf_states, states[fut], text)
            scored = i >= n_calls - grad_calls
            noise = torch.randn(1, NUM_FRAMES, *lat.shape[1:], device=device)
            # no autocast weight cache: the no-grad steps would leave casts that gradient
            # checkpointing does not recompute, and its recomputation check fails
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                x = sampler.denoise(history, current, tok, noise, args.roll_steps, grad=grad and scored)[0]
            if scored:
                graded.append(x[1:])
            buf.append(x[-1].detach())
            buf_states.append(states[fut[-1:]])
        return torch.cat(graded)

    def anchored(lat, states, text, index, n_hist: int, a_t: float):
        """Generative anchoring: re-render ``n_hist`` calls of real history, then the denoising loss on the next call."""
        buf = [lat[index[0]]] * (NUM_HISTORY * 4)
        buf_states = [states[index[:1]]] * (NUM_HISTORY * 4)
        sig = anchor_sigma(a_t)
        with torch.no_grad():
            for i in range(n_hist):
                fut = index[i * STEP : i * STEP + NUM_FRAMES]
                if args.anchor_end_on_real and i == n_hist - 1:
                    frame = lat[fut[-1]]
                else:
                    history, current, tok = call_inputs(buf, buf_states, states[fut], text)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        frame = sampler.denoise(history, current, tok, torch.randn_like(lat[fut])[None], args.roll_steps,
                                                start_sigma=sig, start=lat[fut][None])[0, -1]
                buf.append(frame)
                buf_states.append(states[fut[-1:]])
        fut = index[n_hist * STEP : n_hist * STEP + NUM_FRAMES]
        history = torch.stack([buf[j] for j in HISTORY_IDX])
        target = torch.cat([history, buf[-1][None], lat[fut[1:]]])[None]
        states_in = np.concatenate([np.concatenate([buf_states[j] for j in HISTORY_IDX]), states[fut]])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return sampler.edm_loss(target, tokens(states_in, text))

    def save(name: str, step: int, resumable: bool = False) -> None:
        if rank == 0:
            params = dict(model.named_parameters())
            sd = {n: params[n].detach().to(torch.bfloat16).cpu() for n in names}
            torch.save({"generator": sd, "step": step, "args": vars(args)}, out / name)
            if resumable:
                state = {"generator": {n: params[n].detach().cpu() for n in names}, "optimizer": opt.state_dict(),
                         "step": step, "rng": rng.getstate(), "moments": [(j.ema.mu, j.ema.m2, j.ema.count) for j in judges]}
                torch.save(state, out / ".resume.pt")
                os.replace(out / ".resume.pt", out / "resume.pt")

    start = 0
    if args.resume and (out / "resume.pt").exists():
        state = torch.load(out / "resume.pt", map_location="cpu")
        model.load_state_dict(state["generator"], strict=False)
        opt.load_state_dict(state["optimizer"])
        rng.setstate(state["rng"])
        for j, (mu, m2, count) in zip(judges, state["moments"]):
            j.ema.mu, j.ema.m2, j.ema.count = mu.to(j.ema.mu.device), m2.to(j.ema.m2.device), count
        start = state["step"]
        data_rng.seed(args.seed + 1000 * rank + start)
        del state
        if rank == 0:
            print(f"[ctrlworld-ff] resumed from step {start}", flush=True)

    log = open(out / "metrics.jsonl", "a") if rank == 0 else None
    for step in range(start, args.steps):
        n_calls = rng.randint(args.roll_calls_min, args.roll_calls) if args.roll_calls_min else args.roll_calls
        lat, states, text = episode()
        n = lat.shape[0]
        p0 = data_rng.randrange(n)
        index = pingpong_index(n, p0 + n_calls * STEP + 1)[p0:]
        stats = {"roll_calls": n_calls}
        opt.zero_grad(set_to_none=True)

        if judges:
            warm = step < args.warmup_batches
            x = rollout(lat, states, text, index, n_calls, args.grad_calls, grad=not warm)
            truth = lat[index[(n_calls - args.grad_calls) * STEP + 1 : n_calls * STEP + 1]]
            total = torch.zeros((), device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if lat_judges:
                    feats_x, feats_t = views_as_channels(x[None]), views_as_channels(truth[None])
                    if warm:
                        for j in lat_judges:
                            j.ema.warm_start(j.features(feats_x.detach(), centre_on=feats_t))
                    else:
                        l_ctx, logs = latent_fd_loss(lat_judges, feats_x, centre_on=feats_t)
                        total = total + args.ctx_weight * l_ctx
                        stats.update(logs)
                if pix_judges:
                    with torch.set_grad_enabled(not warm):
                        frames = decode_views(vae, x, scaling)
                    # one judge sees all views; per-view judges each see their view's frames
                    parts = [frames] if len(pix_judges) == 1 else frames.chunk(len(pix_judges))
                    for j, part in zip(pix_judges, parts):
                        if warm:
                            with torch.no_grad():
                                j.ema.warm_start(j.scored_features(part))
                        else:
                            l_real, logs = fd_loss([j], part)
                            total = total + args.real_weight * l_real
                            stats.update(logs)
            if not warm:
                total.backward()
            del x

        if args.fm_weight > 0:
            n_hist = rng.randint(1, args.anchor_calls)
            a_t = rng.uniform(args.anchor_t, args.anchor_t_max) if args.anchor_t_max is not None else args.anchor_t
            q0 = data_rng.randrange(n)
            a_index = pingpong_index(n, q0 + (n_hist + 1) * STEP + 1)[q0:]
            l_anc = anchored(lat, states, text, a_index, n_hist, a_t)
            (args.fm_weight * l_anc).backward()
            stats.update(loss_anchor=float(l_anc.detach()), history_calls=n_hist, anchor_t=a_t)

        allreduce_grads(trainable, world)
        gn = torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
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
