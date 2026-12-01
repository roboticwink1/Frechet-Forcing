#!/usr/bin/env bash
# Wan v2 (Table 3): FF with 15-60 s training rollouts (train_sf.sh ff_v2), then
#   1. checkpoint selection on the validation prompts (select_ckpt.sh, same rule as v1)
#   2. 240 s generation on the MovieGen test prompts and on the in-domain OpenVid captions
#   3. metrics (MovieGen with VBench, as the other Table 3 rows)
#   4. hand the GPUs back to the DROID ablations (droid_train_eval.sh $DROID_AFTER)
# Log: outputs/cvpr27/wan_pipeline.log
set -uo pipefail
export PATH=/cpfs01/xuehan/envs/wanff/bin:$PATH PYTHONPATH=.
LOG=outputs/cvpr27/wan_pipeline.log
say() { echo "[$(date '+%m-%d %H:%M')] $*" | tee -a "$LOG"; }
V=ff_v2
STEPS=${STEPS:-450}

say "v2: waiting for the training lock"
exec 8> outputs/cvpr27/.train.lock
flock 8
say "train $V start ($STEPS steps)"
GPUS=0,1,2,3 STEPS=$STEPS bash experiments/cvpr27/wan/train_sf.sh $V > /dev/null 2>&1
flock -u 8
if [ ! -f outputs/cvpr27/train_wan/$V/last.pt ]; then say "train $V FAILED"; exit 1; fi
say "train $V done"
CANDIDATES=$(seq 150 150 "$STEPS")
bash experiments/cvpr27/wan/select_ckpt.sh $V $CANDIDATES >> "$LOG" 2>&1
say "checkpoint selected for $V: $(python -c "import json;print(json.load(open('outputs/cvpr27/train_wan/$V/selected.json'))['selected_step'])")"

CKPT=outputs/cvpr27/train_wan/$V/selected.pt
TAG=wan_openvid/sf_$V PROMPTS=$(pwd)/assets/eval_splits/openvid_heldout_64.txt GPUS=0,1,2,3 PORT=29697 \
  bash experiments/cvpr27/wan/gen_streaming.sh sf_$V 960 $CKPT > /dev/null 2>&1
say "$V 240 s generated (in-domain)"
GPUS=0,1,2,3 PORT=29696 bash experiments/cvpr27/wan/gen_streaming.sh sf_$V 960 $CKPT > /dev/null 2>&1
say "$V 240 s generated (MovieGen)"

# the DROID ablations need the whole GPUs: start them while the metrics run on one GPU
[ -n "${DROID_AFTER:-}" ] && setsid nohup bash experiments/cvpr27/droid_train_eval.sh $DROID_AFTER > /dev/null 2>&1 < /dev/null &
M="python scripts/eval/wan_t2v_metrics.py --horizons 5,60,240 --clip_ref stats/wan_openvid_heldout_clip_b16.npz --dover_weights ../wan/weights/DOVER/DOVER.pth"
d=outputs/cvpr27/wan_t2v/wan_openvid/sf_$V/960lat
CUDA_VISIBLE_DEVICES=${METRIC_GPU:-1} $M --video_dir $d/videos > $d/metrics.log 2>&1
say "in-domain metrics $V done"
d=outputs/cvpr27/wan_t2v/sf_$V/960lat
CUDA_VISIBLE_DEVICES=${METRIC_GPU:-1} $M --vbench --video_dir $d/videos > $d/metrics.log 2>&1
say "metrics sf_$V/960lat done"
