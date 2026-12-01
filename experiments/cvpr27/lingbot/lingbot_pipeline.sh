#!/usr/bin/env bash
# LingBot-World 2.0 (second backbone, main text): FF and its FM-only control on Sekai, then the
# 225 s Sekai rollouts and drift metrics of base / ff / fm_only. Takes priority over the Wan
# sf_long pipeline (resumable): waits for the LingBot reference statistics (gap_queue_1026.sh),
# pauses Wan, trains, and relaunches Wan at the end.
# Log: outputs/cvpr27/wan_pipeline.log
set -uo pipefail
LOG=outputs/cvpr27/wan_pipeline.log
say() { echo "[$(date '+%m-%d %H:%M')] $*" >> "$LOG"; }
# the Sekai base paper eval (rerun on GPUs 1-3 while the statistics are computed) must finish first
until grep -q "Sekai paper evals:" "$LOG"; do sleep 60; done
while pgrep -u xuehan -f "[e]val_paper_sekai.py --checkpoints base=" > /dev/null; do sleep 60; done  # rerun already going
if [ ! -f outputs/cvpr27/paper_sekai/base/results.json ]; then
  GPUS=1,2,3 PORT=29553 bash experiments/cvpr27/sekai_paper_eval.sh base checkpoints/miniworld1b_sekai_base.pt
fi
say "Sekai paper eval base (rerun): $( [ -f outputs/cvpr27/paper_sekai/base/results.json ] && echo done || echo FAILED )"
until grep -q "LingBot reference statistics" "$LOG"; do sleep 60; done
sleep 60
# pause Wan (it resumes from resume.pt)
for p in $(pgrep -u xuehan -f "[s]f_long_pipeline.sh"); do kill $p; done
sleep 2
for p in $(pgrep -u xuehan -f "[w]an_ff.train"); do kill $p; done
sleep 30
say "LingBot pipeline: Wan paused; train lingbot ff start"
exec 8> outputs/cvpr27/.train.lock
flock 8
T=outputs/cvpr27/train_lingbot
# each model is scored right after its training, so the FF result does not wait for the control
for v in ff fm_only; do
  GPUS=0,1,2,3 bash experiments/cvpr27/lingbot/train_lingbot.sh $v > /dev/null 2>&1
  if [ -f $T/$v/last.pt ]; then
    PYTHONPATH=. /cpfs01/xuehan/envs/wanff/bin/python -m lingbot_ff.export $T/$v/last.pt $T/$v/export > /dev/null 2>&1
    say "train lingbot $v done"
    bash experiments/cvpr27/lingbot/gen_sekai.sh sekai_$v $T/$v/export && say "lingbot $v Sekai rollouts and drift done"
  else
    say "train lingbot $v FAILED"
  fi
done
flock -u 8
DROID_AFTER="no_real no_ctx no_anc ff_retrain:ff" setsid nohup bash experiments/cvpr27/wan/sf_long_pipeline.sh > /dev/null 2>&1 < /dev/null &
say "LingBot pipeline done; Wan sf_long relaunched"
