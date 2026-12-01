"""Use GPUs as soon as other users free them: opportunistic Wan generation workers.

Every ``--interval`` seconds, a GPU with at least ``--min_free_gb`` free memory and less than
``--max_util`` % utilisation (two samples), and without one of our workers yet, gets a
single-GPU ``wan_ff.generate`` worker for the first job in ``--queue`` that still has missing
videos. Workers claim prompts, so they cooperate with the main runs on the same directory.
Nothing is started while a training holds ``outputs/cvpr27/.train.lock``.

Queue file: one job per line, ``<config.yaml> <prompts.txt> <output dir>``; ``#`` comments.
"""

import argparse
import fcntl
import os
import subprocess
import time
from pathlib import Path

PY = "/cpfs01/xuehan/envs/wanff/bin/python"


def gpu_state():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.total,memory.used,utilization.gpu", "--format=csv,noheader,nounits"]
    ).decode()
    return {int(r[0]): (float(r[1]) - float(r[2])) / 1024 for r in (l.split(", ") for l in out.strip().splitlines())}, {
        int(r[0]): float(r[3]) for r in (l.split(", ") for l in out.strip().splitlines())
    }


def training_running(lock: Path) -> bool:
    with open(lock, "a") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fh, fcntl.LOCK_UN)
            return False
        except BlockingIOError:
            return True


def missing(prompts: str, out: str) -> int:
    n = sum(1 for l in open(prompts) if l.strip())
    return sum(not (Path(out) / f"{i:03d}.mp4").exists() for i in range(n))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--queue", default="outputs/cvpr27/elastic_queue.txt")
    p.add_argument("--min_free_gb", type=float, default=45)
    p.add_argument("--max_util", type=float, default=70)
    p.add_argument("--interval", type=int, default=120)
    args = p.parse_args()
    lock = Path("outputs/cvpr27/.train.lock")
    workers = {}  # gpu -> Popen
    log = open("outputs/cvpr27/gpu_watch.log", "a")
    while True:
        workers = {g: w for g, w in workers.items() if w.poll() is None}
        jobs = []
        if Path(args.queue).exists():
            for line in open(args.queue):
                if line.strip() and not line.startswith("#"):
                    cfg, prompts, out = line.split()
                    if Path(cfg).exists() and missing(prompts, out) > 0:
                        jobs.append((cfg, prompts, out))
        if jobs and not training_running(lock):
            free1, util1 = gpu_state()
            time.sleep(10)
            free2, util2 = gpu_state()
            for g in sorted(free1):
                if g in workers or min(free1[g], free2[g]) < args.min_free_gb or max(util1[g], util2[g]) > args.max_util:
                    continue
                cfg, prompts, out = jobs[0]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONPATH=".", RANK="0", WORLD_SIZE="1", LOCAL_RANK="0")
                workers[g] = subprocess.Popen(
                    [PY, "-m", "wan_ff.generate", "--config", cfg, "--prompts", prompts, "--out", out],
                    env=env, stdout=open(Path(out).parent / f"elastic_gpu{g}.log", "a"), stderr=subprocess.STDOUT,
                )
                log.write(f"{time.strftime('%m-%d %H:%M')} gpu{g} free={free2[g]:.0f}GB util={util2[g]:.0f}% -> {out}\n")
                log.flush()
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
