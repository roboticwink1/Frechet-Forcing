#!/usr/bin/env bash
# Loss-weight sensitivity on Sekai (MiniWorld-1B, authors' protocol): full FF with one weight moved
# at a time to 2 or 0.5 (weight 1 is ff_retrain). Each run is the train_sekai.sh recipe followed by
# sekai_paper_eval.sh. outputs/cvpr27/train_sekai/w_<tag>/SKIP drops a queued run.
# Usage: GPUS=0,1,2,3 bash experiments/cvpr27/sekai/sekai_weight_queue.sh
# Log: outputs/cvpr27/droid_pipeline.log; results: outputs/cvpr27/paper_sekai/sekai_w_<tag>/
set -uo pipefail
export PATH=/cpfs01/xuehan/envs/miniworld/bin:$PATH PYTHONPATH=.
LOG=outputs/cvpr27/droid_pipeline.log
GPUS=${GPUS:-0,1,2,3}
say() { echo "[$(date '+%m-%d %H:%M')] $*" >> "$LOG"; }
exec 8> outputs/cvpr27/.train.lock
flock 8
say "Sekai weight sweep start on GPUs $GPUS"
for spec in "anc2:--fm_weight 2.0" "anc0.5:--fm_weight 0.5" \
            "ctx2:--latent_fd_weight 2.0" "ctx0.5:--latent_fd_weight 0.5" \
            "real2:--fd_weight 2.0" "real0.5:--fd_weight 0.5"; do
  tag=${spec%%:*}; T=outputs/cvpr27/train_sekai/w_$tag
  if [ -f $T/SKIP ]; then say "Sekai weight $tag skipped (SKIP file)"; continue; fi
  if [ ! -f $T/last.pt ]; then
    say "Sekai weight $tag train start"
    GPUS=$GPUS OUT=$T SAVE_EVERY=225 bash experiments/cvpr27/sekai/train_sekai.sh ff ${spec#*:} > /dev/null 2>&1
  fi
  if [ -f $T/last.pt ]; then
    GPUS=$GPUS PORT=29543 bash experiments/cvpr27/sekai_paper_eval.sh sekai_w_$tag $T/last.pt \
      && say "Sekai weight $tag protocol ok" || say "Sekai weight $tag protocol FAILED"
  else
    say "Sekai weight $tag train FAILED"
  fi
done
flock -u 8
say "Sekai weight sweep end"
