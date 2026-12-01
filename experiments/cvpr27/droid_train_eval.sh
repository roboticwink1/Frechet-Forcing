#!/usr/bin/env bash
# Train and evaluate DROID models one at a time under the shared training lock, with the paper's
# evaluation: the authors' scripts/eval_paper_droid.py on their 32 episodes
# (assets/droid_episodes_32.json), 1024 latents (+16 tail) per episode, 4 GPUs.
# Usage: bash experiments/cvpr27/droid_train_eval.sh <run> [<run> ...]
#   <variant>          train train_droid.sh <variant>, then evaluate it
#   <tag>:<variant>    the same under another name (e.g. ff_retrain:ff, our own run of the full
#                      recipe, kept apart from the released FF checkpoint)
#   <tag>=<checkpoint> evaluate an existing checkpoint only
#   WAIT_FOR=<process pattern>  start only once no process matching the pattern is left
# Results: outputs/cvpr27/paper_droid/<tag>/{results.json,<tag>_rows.pt}; log: outputs/cvpr27/droid_pipeline.log
set -uo pipefail
export PATH=/cpfs01/xuehan/envs/miniworld/bin:$PATH PYTHONPATH=.
LOG=outputs/cvpr27/droid_pipeline.log
say() { echo "[$(date '+%m-%d %H:%M')] $*" | tee -a "$LOG"; }

evaluate() {  # tag checkpoint
  local out=outputs/cvpr27/paper_droid/$1
  # an elastic run (droid_elastic_eval.sh) may already be evaluating this tag on a spare GPU
  while [ -f $out/.elastic.pid ] && kill -0 "$(cat $out/.elastic.pid)" 2>/dev/null; do sleep 120; done
  [ -f $out/results.json ] && { say "eval $1: already done"; return; }
  if GPUS=0,1,2,3 PORT=${EVAL_PORT:-29521} bash experiments/cvpr27/droid_paper_eval.sh "$1" "$2"; then
    say "eval $1 done"; tail -n 9 $out/eval.log >> "$LOG"
  else
    say "eval $1 FAILED"
  fi
}

if [ -n "${WAIT_FOR:-}" ]; then
  while pgrep -u xuehan -f "$WAIT_FOR" > /dev/null; do sleep 60; done
fi
exec 8> outputs/cvpr27/.train.lock
for run in "$@"; do
  flock 8
  if [[ $run == *=* ]]; then
    evaluate "${run%%=*}" "${run#*=}"
    flock -u 8; continue
  fi
  v=${run%%:*}; variant=${run#*:}
  # outputs/cvpr27/train_droid/<tag>/SKIP drops a queued run without restarting the queue
  if [ -f outputs/cvpr27/train_droid/$v/SKIP ]; then say "train $v skipped (SKIP file)"; flock -u 8; continue; fi
  say "train $v start"
  env GPUS=0,1,2,3 OUT=outputs/cvpr27/train_droid/$v bash experiments/cvpr27/train_droid.sh "$variant" > /dev/null 2>&1
  if [ ! -f outputs/cvpr27/train_droid/$v/last.pt ]; then say "train $v FAILED"; flock -u 8; continue; fi
  say "train $v done"
  evaluate "$v" outputs/cvpr27/train_droid/$v/last.pt
  flock -u 8
done
say "DROID queue done ($*)"
