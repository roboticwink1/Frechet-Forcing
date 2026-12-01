"""LingBot-World rollouts for the authors' Sekai protocol (``scripts/eval_paper_sekai.py``).

Same clips, trajectories and turn forks as the MiniWorld evaluation: each clip follows its
recorded camera path for 1789 frames and then the relative motion of the next held-out clips,
to 4001 frames (frame k of the rollout is source frame k, as for MiniWorld); the turn branches
leave the trajectory at frames 893 and 3581 (latents 224 and 896) with a constant left or right
yaw for 12 latents. LingBot generates from the clip's first frame (image condition) and its
caption with its deployed causal-fast sampler (``LingBotStream``: chunks of 3 latents, 4 steps).
A branch continues the main rollout's KV cache from the chunk where its poses diverge, with the
same noise; its Plücker embedding is computed on the branch trajectory with the main
trajectory's translation normaliser (LingBot divides by the largest step of the whole path), so
the shared prefix is conditioned identically.

Frames are resized to the protocol's 240x320 as the dataset resizes the source videos and saved
losslessly; ``eval_paper_sekai.py --videos`` scores them with the MiniWorld metrics code.
Output: ``<out>/clip{index:04d}.mp4`` (4001 frames) and ``clip{index:04d}_t{prefix}{L,R}.mp4``
(the branch from its origin frame on).

Usage: CUDA_VISIBLE_DEVICES=0 python -m lingbot_ff.gen_paper_sekai --ckpt <dir> --out <dir> --shard 0 --num_shards 4
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from lingbot_ff import FRAMES_PER_BLOCK, H, W, use_lingbot

use_lingbot()

from miniworld.conditioning.poses import chain_poses  # noqa: E402
from miniworld.data.sekai import pose18_to_pose16  # noqa: E402
from miniworld.eval.paper import (  # noqa: E402
    SEKAI_GT_LATENTS, SEKAI_LATENTS, TURN_DEG_PER_FRAME, TURN_LATENTS, TURN_PREFIXES,
    frame_of_latent, rgb_len, turn_poses,
)
from lingbot_ff.stream import LingBotConfig, LingBotStream, image_condition, load_lingbot, plucker, trans_scale  # noqa: E402

OUT_HW = (240, 320)
Y_HEAD = 33


def c2w_of(pose16: torch.Tensor, n_frames: int) -> torch.Tensor:
    """OpenCV camera-to-world ``(n_frames, 4, 4)``, the last pose repeated to fill."""
    w2c = torch.eye(4, dtype=torch.float64).repeat(len(pose16), 1, 1)
    w2c[:, :3, :] = pose16[:, 4:].double().reshape(-1, 3, 4)
    c2w = torch.linalg.inv(w2c)
    if n_frames > len(c2w):
        c2w = torch.cat([c2w, c2w[-1:].expand(n_frames - len(c2w), -1, -1)])
    return c2w[:n_frames].float()


def first_frame(path: Path) -> torch.Tensor:
    from decord import VideoReader, cpu

    x = torch.from_numpy(VideoReader(str(path), ctx=cpu(0))[0].asnumpy()).permute(2, 0, 1).float() / 255.0
    x = F.interpolate(x[None], size=(H, W), mode="bicubic", align_corners=False).clamp(0, 1)[0]
    return x * 2 - 1


class FrameWriter:
    """Decode latents one at a time with the causal Wan2.1 decoder, resize, collect uint8 frames."""

    def __init__(self, vae):
        self.vae = vae

    @torch.no_grad()
    def __call__(self, latents: torch.Tensor, keep_from: int = 0) -> torch.Tensor:
        """``latents`` (T, C, h, w); frames of latents ``keep_from..`` (earlier ones only warm the decoder)."""
        model = self.vae.model
        mean = self.vae.mean.to(latents.device, torch.float32).view(1, -1, 1, 1, 1)
        std = self.vae.std.to(latents.device, torch.float32).view(1, -1, 1, 1, 1)
        z = latents.permute(1, 0, 2, 3).unsqueeze(0).float() * std + mean
        x = model.conv2(z)
        model.clear_cache()
        out = []
        for i in range(x.shape[2]):
            model._conv_idx = [0]
            rgb = model.decoder(x[:, :, i : i + 1], feat_cache=model._feat_map, feat_idx=model._conv_idx)
            if i < keep_from:
                continue
            rgb = ((rgb[0].float().clamp(-1, 1) + 1) * 0.5).permute(1, 0, 2, 3)  # (t, 3, H, W)
            rgb = F.interpolate(rgb, size=OUT_HW, mode="bicubic", antialias=True, align_corners=False)
            out.append((rgb.clamp(0, 1) * 255).round().to(torch.uint8).cpu())
        model.clear_cache()
        return torch.cat(out)


def save(path: Path, frames: torch.Tensor) -> None:
    import torchvision

    tmp = path.with_suffix(".tmp.mp4")
    torchvision.io.write_video(str(tmp), frames.permute(0, 2, 3, 1).contiguous(), fps=16,
                               video_codec="libx264rgb", options={"crf": "0", "preset": "veryfast"})
    tmp.rename(path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--assets", default="../lingbot/weights/lingbot-world-v2-14b-causal-fast")
    p.add_argument("--out", required=True)
    p.add_argument("--data_root", default="data/sekai_split/eval/videos")
    p.add_argument("--pose_dir", default="data/sekai_split/eval/poses")
    p.add_argument("--clips", default="assets/sekai_clips_32.json")
    p.add_argument("--prompts", default="outputs/cvpr27/lingbot/sekai_actions", help="<stem>/prompt.txt")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    args = p.parse_args()

    from wan.configs import WAN_CONFIGS
    from wan.modules.t5 import T5EncoderModel
    from wan.modules.vae2_1 import Wan2_1_VAE

    device = torch.device("cuda")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    clips = json.load(open(args.clips))
    stems = [c["stem"] for c in clips]
    n_gt, n_all = rgb_len(SEKAI_GT_LATENTS), rgb_len(SEKAI_LATENTS)
    n_lat = math.ceil(SEKAI_LATENTS / FRAMES_PER_BLOCK) * FRAMES_PER_BLOCK  # 1002
    forks = {pre: pre // FRAMES_PER_BLOCK for pre in TURN_PREFIXES}  # block whose poses change first

    config = WAN_CONFIGS["i2v-1.3B"]
    assets = Path(args.assets)
    t5 = T5EncoderModel(text_len=config.text_len, dtype=config.t5_dtype, device=device,
                        checkpoint_path=str(assets / config.t5_checkpoint), tokenizer_path=str(assets / config.t5_tokenizer))
    vae = Wan2_1_VAE(vae_pth=str(assets / config.vae_checkpoint), device=device)
    cfg = LingBotConfig()
    model = load_lingbot(args.ckpt, cfg, dtype=torch.bfloat16).to(device).eval().requires_grad_(False)
    stream = LingBotStream(model, cfg)
    write = FrameWriter(vae)

    def pose_file(stem: str) -> torch.Tensor:
        return pose18_to_pose16(torch.load(Path(args.pose_dir) / f"{stem}.pt", weights_only=False))

    for order, clip in enumerate(clips):
        if order % args.num_shards != args.shard:
            continue
        idx, stem = clip["index"], clip["stem"]
        names = [f"clip{idx:04d}.mp4"] + [f"clip{idx:04d}_t{pre}{s}.mp4" for pre in TURN_PREFIXES for s in "LR"]
        if all((out / n).exists() for n in names):
            continue
        # the protocol's trajectory: recorded path, then the next clips' motion (eval_paper_sekai.py)
        n_donors = max(0, math.ceil((n_all - n_gt) / max(n_gt - 1, 1)))
        donors = [pose_file(stems[(order + k) % len(stems)])[:n_gt] for k in range(1, n_donors + 1)]
        poses = chain_poses(pose_file(stem)[:n_gt], donors, n_all)
        k = poses[0, :4].double()
        K = torch.tensor([k[0] * W, k[1] * H, k[2] * W, k[3] * H], dtype=torch.float32, device=device)
        scale = trans_scale(c2w_of(poses, rgb_len(n_lat)), n_lat)

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            prompt = (Path(args.prompts) / stem / "prompt.txt").read_text().strip()
            context = t5([prompt], device)[0]
            img = first_frame(Path(args.data_root) / f"{stem}.mp4").to(device)
            video = torch.cat([img[:, None], torch.zeros(3, 4 * (Y_HEAD - 1), H, W, device=device)], dim=1)
            y_head = vae.encode([video])[0].permute(1, 0, 2, 3)  # (33, 16, h, w)
            cond = {
                "context": context.to(torch.bfloat16),
                "y": image_condition(y_head.to(torch.bfloat16), n_lat),
                "plucker": plucker(c2w_of(poses, rgb_len(n_lat)), K, n_lat, scale).to(torch.bfloat16),
            }
            gen = torch.Generator(device="cpu").manual_seed(args.seed * 100003 + idx)
            noise = torch.randn(16, n_lat, *y_head.shape[2:], generator=gen).permute(1, 0, 2, 3)[None].to(device, torch.bfloat16)

            stream.reset(1, torch.bfloat16, device)
            snaps, blocks = {}, []
            for j in range(n_lat // FRAMES_PER_BLOCK):
                for pre, fb in forks.items():
                    if fb == j:
                        snaps[pre] = (copy.deepcopy(stream.kv), list(blocks))
                s = j * FRAMES_PER_BLOCK
                x0 = stream.denoise_block(noise[:, s : s + FRAMES_PER_BLOCK], cond, s)
                stream.commit(x0, cond, s)
                blocks.append(x0)
            main = torch.cat(blocks, 1)[0, :SEKAI_LATENTS]

            branches = {}
            for pre, fb in forks.items():
                end = pre + TURN_LATENTS  # the authors' branch has latents 0 .. end - 1
                n_b = math.ceil(end / FRAMES_PER_BLOCK) * FRAMES_PER_BLOCK
                for sign, tag in ((1.0, "L"), (-1.0, "R")):
                    bp = turn_poses(poses, frame_of_latent(pre) + 1, 4 * TURN_LATENTS, sign * TURN_DEG_PER_FRAME)
                    bcond = dict(cond, plucker=plucker(c2w_of(bp, rgb_len(n_b)), K, n_b, scale).to(torch.bfloat16))
                    kv, prev = snaps[pre]
                    stream.kv = copy.deepcopy(kv)
                    bl = list(prev)
                    for j in range(fb, n_b // FRAMES_PER_BLOCK):
                        s = j * FRAMES_PER_BLOCK
                        x0 = stream.denoise_block(noise[:, s : s + FRAMES_PER_BLOCK], bcond, s)
                        stream.commit(x0, bcond, s)
                        bl.append(x0)
                    branches[(pre, tag)] = torch.cat(bl, 1)[0, :end]
            del snaps

        frames = write(main)
        assert frames.shape[0] == n_all, frames.shape
        save(out / names[0], frames)
        for (pre, tag), lat in branches.items():
            warm = 8  # latents decoded only to warm the causal decoder
            tail = write(lat[pre - warm :], keep_from=warm)  # frames of latents pre .. end - 1, from frame_of_latent(pre)
            save(out / f"clip{idx:04d}_t{pre}{tag}.mp4", tail)
        print(f"[paper-sekai-lingbot] shard {args.shard}: clip {idx} done", flush=True)


if __name__ == "__main__":
    main()
