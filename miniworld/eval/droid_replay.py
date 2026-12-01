"""DROID forward-backward replay protocol for long-horizon evaluation.

A pick-and-place episode played in reverse remains a valid manipulation sequence, so
alternating an episode forwards and backwards gives a reference video of arbitrary length.
This module selects the held-out episodes used by the protocol and builds the replayed
commands and ground-truth frame indices.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch

from miniworld.vae.codec import StreamingVAEDecoder

# Tasks whose effect is not undone by replaying the trajectory backwards (paper: pouring,
# wiping, folding, opening), plus deformable objects and drops, whose reversal is not a
# physically valid manipulation (plush toys, pillows and sticky tape included). Rigid pick-and-place, including placing into containers
# or onto other objects, stays: played backwards it is again a pick-and-place.
IRREVERSIBLE = re.compile(
    r"\b(pour\w*|wip\w*|scrub\w*|fold\w*|unfold\w*|open\w*|clos\w*|drawer|cabinet|door|lid|cap|"
    r"faucet|tap|spill|stack\w*|turn\w*|flip\w*|press\w*|push\w*|cut\w*|wash\w*|clean\w*|"
    r"scoop\w*|stir\w*|unzip\w*|zip\w*|hang\w*|drop\w*|throw\w*|bin|trash\w*|garbage|"
    r"bag\w*|laundry|cloth\w*|towel\w*|shirt\w*|shorts|jersey|sock\w*|napkin\w*|paper\w*|"
    r"tissue\w*|blanket\w*|plush\w*|pillow\w*|cushion\w*|tape)\b",
    re.IGNORECASE,
)


def is_reversible(tasks: Sequence[str]) -> bool:
    text = " ".join(tasks).strip()
    return bool(text) and "not provided" not in text and not IRREVERSIBLE.search(text)


def select_replay_episodes(
    data_root: str,
    *,
    episode_from: int = 55000,
    min_len: int = 240,
    max_len: int = 600,
    num: int = 32,
) -> Dict[str, object]:
    """Pick ``num`` evenly spaced reversible held-out episodes of ``min_len..max_len`` frames."""
    path = Path(data_root) / "meta" / "episodes.jsonl"
    pool: List[Dict[str, object]] = []
    with open(path) as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            if int(rec["episode_index"]) < episode_from or not rec.get("success", True):
                continue
            if not (min_len <= int(rec["length"]) <= max_len):
                continue
            if is_reversible(rec.get("tasks", [])):
                pool.append(rec)
    pool.sort(key=lambda r: int(r["episode_index"]))
    stride = len(pool) / num
    chosen = [pool[int(i * stride)] for i in range(min(num, len(pool)))]
    return {
        "source": "temporary split (authors' list not yet received); manually checked",
        "rule": {
            "episode_from": episode_from,
            "min_len": min_len,
            "max_len": max_len,
            "irreversible_regex": IRREVERSIBLE.pattern,
        },
        "pool_size": len(pool),
        "episodes": [
            {"episode_index": int(r["episode_index"]), "length": int(r["length"]), "task": r["tasks"][0]}
            for r in chosen
        ],
    }


def load_episode_list(path: str) -> List[int]:
    return [int(e["episode_index"]) for e in json.loads(Path(path).read_text())["episodes"]]


@torch.no_grad()
def stream_decode_uint8(vae, latents: torch.Tensor, chunk: int = 8) -> np.ndarray:
    """Stream-decode ``(1, C, T_lat, h, w)`` latents to ``(T_rgb, H, W, 3)`` uint8."""
    decoder = StreamingVAEDecoder(vae)
    decoder.begin()
    outs = []
    try:
        for s in range(0, latents.shape[2], chunk):
            rgb = decoder.step(latents[:1, :, s : s + chunk].float())[0]
            u8 = ((rgb.float().clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8)
            outs.append(u8.permute(1, 2, 3, 0).cpu().numpy())
    finally:
        decoder.end()
    return np.concatenate(outs, axis=0)
