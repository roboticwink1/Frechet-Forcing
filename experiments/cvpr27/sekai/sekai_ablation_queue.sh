#!/usr/bin/env bash
# MiniWorld Sekai component ablation (user, 10-29: after the DROID ablation queue, before the LingBot
# appendix ablation). For each <tag>[:<variant>]: train with train_sekai.sh, then the authors' Sekai
# protocol, which adds turn accuracy (action following) to the DROID metrics.
# Usage: bash experiments/cvpr27/sekai/sekai_ablation_queue.sh no_anc no_real no_ctx ff_retrain:ff
# outputs/cvpr27/train_sekai/<tag>/SKIP drops a queued run without restarting the queue.
# Log: outputs/cvpr27/droid_pipeline.log; results: outputs/cvpr27/paper_sekai/<tag>/
set -uo pipefail
export PATH=/cpfs01/xuehan/envs/miniworld/bin:$PATH PYTHONPATH=.
LOG=outputs/cvpr27/droid_pipeline.log
say() { echo "[$(date '+%m-%d %H:%M')] $*" >> "$LOG"; }
AFTER=${AFTER:-DROID queue done (no_ctx}  # log line that releases this queue
seen=$(grep -c "$AFTER" $LOG)
until [ $(grep -c "$AFTER" $LOG) -gt $seen ]; do sleep 60; done
exec 8> outputs/cvpr27/.train.lock
flock 8
say "Sekai ablation queue start: $*"
for run in "$@"; do
  tag=${run%%:*}; variant=${run#*:}
  T=outputs/cvpr27/train_sekai/$tag
  if [ -f $T/SKIP ]; then say "train sekai $tag skipped (SKIP file)"; continue; fi
  if [ ! -f $T/last.pt ]; then
    say "train sekai $tag start"
    GPUS=0,1,2,3 OUT=$T bash experiments/cvpr27/sekai/train_sekai.sh $variant > /dev/null 2>&1
  fi
  if [ -f $T/last.pt ]; then
    say "train sekai $tag done"
    GPUS=0,1,2,3 PORT=29543 bash experiments/cvpr27/sekai_paper_eval.sh sekai_$tag $T/last.pt \
      && say "Sekai protocol sekai_$tag done" || say "Sekai protocol sekai_$tag FAILED"
  else
    say "train sekai $tag FAILED"
  fi
done
flock -u 8
say "Sekai ablation queue done ($*)"
