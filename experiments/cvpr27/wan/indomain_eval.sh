#!/usr/bin/env bash
# In-domain variant of the Table 3 protocol: prompts are the captions of 64 held-out OpenVid
# clips (assets/eval_splits/openvid_heldout_64.txt, distinct source videos), so the CLIP-FD
# reference (VAE reconstructions of held-out OpenVid clips) comes from the prompts' own
# distribution, as the real episodes do on DROID. Started after the Table 3 generation.
# Results: outputs/cvpr27/wan_t2v/wan_openvid/<method>/960lat/videos/metrics.json
set -uo pipefail
export PATH=/cpfs01/xuehan/envs/wanff/bin:$PATH PYTHONPATH=.
LOG=outputs/cvpr27/wan_pipeline.log
say() { echo "[$(date '+%m-%d %H:%M')] $*" | tee -a "$LOG"; }
PROMPTS=$(pwd)/assets/eval_splits/openvid_heldout_64.txt

until grep -q "60 s baselines generated" "$LOG"; do sleep 300; done
say "in-domain (OpenVid held-out captions) generation start"
for m in "sf_ff outputs/cvpr27/train_wan/ff/selected.pt" "self_forcing"; do
  set -- $m
  TAG=wan_openvid/$1 PROMPTS=$PROMPTS GPUS=0,1,2,3 PORT=29695 \
    bash experiments/cvpr27/wan/gen_streaming.sh "$1" 960 ${2:-} > /dev/null 2>&1
  say "in-domain $1 240 s generated"
done
for m in sf_ff self_forcing; do
  d=outputs/cvpr27/wan_t2v/wan_openvid/$m/960lat/videos
  CUDA_VISIBLE_DEVICES=${METRIC_GPU:-1} python scripts/eval/wan_t2v_metrics.py --video_dir $d --horizons 5,60,240 \
    --clip_ref stats/wan_openvid_heldout_clip_b16.npz --dover_weights ../wan/weights/DOVER/DOVER.pth > $d/../metrics.log 2>&1
  say "in-domain metrics $m done"
done
