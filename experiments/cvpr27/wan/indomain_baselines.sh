#!/usr/bin/env bash
# Table 3, OpenVid held-out columns for the released 60 s baselines: CausVid, Rolling Forcing and
# LongLive on the 64 held-out OpenVid captions (Self Forcing already has 240 s in-domain rollouts,
# whose first 60 s are scored at the same horizon; the ode_* rows come from v3_pipeline.sh).
# Runs after the Wan v2 generation and before the DROID ablations: it takes the training lock
# as soon as v2 has finished training, so that no DROID training starts while it generates.
# Results: outputs/cvpr27/wan_t2v/wan_openvid/<method>/<length>/metrics.json
set -uo pipefail
export PATH=/cpfs01/xuehan/envs/wanff/bin:$PATH PYTHONPATH=.
LOG=outputs/cvpr27/wan_pipeline.log
say() { echo "[$(date '+%m-%d %H:%M')] $*" | tee -a "$LOG"; }
export PROMPTS=$(pwd)/assets/eval_splits/openvid_heldout_64.txt

# SKIP_WAIT=1: started by a pipeline that has already freed the GPUs
[ -n "${SKIP_WAIT:-}" ] || until grep -q -E "train ff_v2 (done|FAILED)" "$LOG"; do sleep 120; done
exec 8> outputs/cvpr27/.train.lock
flock 8
[ -n "${SKIP_WAIT:-}" ] || until grep -q -E "ff_v2 240 s generated \(MovieGen\)|train ff_v2 FAILED" "$LOG"; do sleep 120; done
say "in-domain 60 s baselines: generation start"
TAG=wan_openvid/longlive GPUS=0,1,2,3 PORT=29699 bash experiments/cvpr27/wan/gen_streaming.sh longlive 240 > /dev/null 2>&1
TAG=wan_openvid/rolling_forcing GPUS=0,1,2,3 PORT=29700 bash experiments/cvpr27/wan/gen_rolling_forcing.sh 240 > /dev/null 2>&1
TAG=wan_openvid/causvid GPUS="0 1 2 3" bash experiments/cvpr27/wan/gen_causvid.sh 14 > /dev/null 2>&1
say "in-domain 60 s baselines: generated"
flock -u 8

for d in longlive/240lat rolling_forcing/240lat causvid/14roll; do
  dir=outputs/cvpr27/wan_t2v/wan_openvid/$d
  CUDA_VISIBLE_DEVICES=${METRIC_GPU:-2} python scripts/eval/wan_t2v_metrics.py --video_dir $dir --horizons 5,60 \
    --clip_ref stats/wan_openvid_heldout_clip_b16.npz --dover_weights ../wan/weights/DOVER/DOVER.pth > $dir/metrics.log 2>&1
  say "in-domain metrics $d done"
done
