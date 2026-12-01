#!/usr/bin/env bash
# One-off queue for the 10-26 Wan pause:
#   1. LingBot drift probe on the 32 Sekai clips (missing ones, one worker per GPU)
#   2. together: LingBot drift metrics, Sekai paper evals (base, ff), LingBot Sekai training data
#   3. LingBot reference statistics (one gradient block: lingbot_ff/train.py fits 1 in ~100 GB), then resume the Wan sf_long pipeline (resume.pt)
# Log: outputs/cvpr27/wan_pipeline.log
set -uo pipefail
LOG=outputs/cvpr27/wan_pipeline.log
say() { echo "[$(date '+%m-%d %H:%M')] $*" >> "$LOG"; }
while pgrep -u xuehan -f "[r]un_probe.sh" > /dev/null; do sleep 30; done
bash outputs/cvpr27/lingbot/run_probe.sh  # clips still missing (skips finished ones)
say "LingBot probe done ($(ls outputs/cvpr27/lingbot/probe/0*.mp4 | wc -l)/32 rollouts); Sekai evals and LingBot data start"
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. /cpfs01/xuehan/envs/miniworld/bin/python -m lingbot_ff.drift_probe \
  --videos outputs/cvpr27/lingbot/probe --actions outputs/cvpr27/lingbot/sekai_actions > outputs/cvpr27/lingbot/probe/drift.log 2>&1 &
GPUS=0,1,2,3 PORT=29551 bash experiments/cvpr27/sekai_paper_eval.sh base checkpoints/miniworld1b_sekai_base.pt &
GPUS=0,1,2,3 PORT=29552 bash experiments/cvpr27/sekai_paper_eval.sh ff checkpoints/miniworld1b_sekai_frechet_forcing.pt &
for s in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$s PYTHONPATH=. /cpfs01/xuehan/envs/wanff/bin/python -m lingbot_ff.prepare_sekai \
    --out ../lingbot/data/sekai_train --max_clips 480 --shard $s --num_shards 4 > ../lingbot/data/prepare_shard$s.log 2>&1 &
done
wait
say "Sekai paper evals: base $( [ -f outputs/cvpr27/paper_sekai/base/results.json ] && echo done || echo FAILED ), ff $( [ -f outputs/cvpr27/paper_sekai/ff/results.json ] && echo done || echo FAILED ); LingBot data $(ls ../lingbot/data/sekai_train/*.pt | wc -l) clips"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /cpfs01/xuehan/envs/wanff/bin/python -m wan_ff.ref_stats --data ../lingbot/data/sekai_train \
  --out_prefix stats/lingbot_sekai_k1 --grad_blocks 1 --decode_warm 2 --decode_latents 2 --max_clips 240 > ../lingbot/data/ref_stats.log 2>&1
say "LingBot reference statistics: $(ls stats/lingbot_sekai_k1_* 2>/dev/null | tr '\n' ' '); resuming sf_long pipeline"
DROID_AFTER="no_real no_ctx no_anc ff_retrain:ff" setsid nohup bash experiments/cvpr27/wan/sf_long_pipeline.sh > /dev/null 2>&1 < /dev/null &
