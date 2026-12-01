#!/usr/bin/env bash
# MiniWorld Sekai baselines (user, 10-28: after Wan, before the DROID ablations). Waits until the
# Wan in-domain baselines hold the training lock, queues on it so that it takes the lock when
# they release it (the DROID queue starts only after that), then for each variant: train, then
# the authors' Sekai protocol. Log: outputs/cvpr27/wan_pipeline.log
set -uo pipefail
export PATH=/cpfs01/xuehan/envs/miniworld/bin:$PATH PYTHONPATH=.
LOG=outputs/cvpr27/wan_pipeline.log
say() { echo "[$(date '+%m-%d %H:%M')] $*" >> "$LOG"; }
until grep -q "in-domain 60 s baselines: generation start" <(tail -n +${LOG_FROM:-1} "$LOG"); do sleep 60; done
exec 8> outputs/cvpr27/.train.lock
flock 8
say "MiniWorld Sekai baselines start: ${*}"
for v in "$@"; do
  if [ ! -f outputs/cvpr27/train_sekai/$v/last.pt ]; then
    GPUS=0,1,2,3 bash experiments/cvpr27/sekai/train_sekai.sh $v > /dev/null 2>&1
  fi
  if [ -f outputs/cvpr27/train_sekai/$v/last.pt ]; then
    say "train sekai $v done"
    GPUS=0,1,2,3 PORT=29543 bash experiments/cvpr27/sekai_paper_eval.sh $v outputs/cvpr27/train_sekai/$v/last.pt \
      && say "MiniWorld Sekai protocol $v done" || say "MiniWorld Sekai protocol $v FAILED"
  else
    say "train sekai $v FAILED"
  fi
done
flock -u 8
say "MiniWorld Sekai baselines done"
