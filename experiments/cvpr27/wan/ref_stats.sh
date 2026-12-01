#!/usr/bin/env bash
# Reference statistics for FF on Wan2.1 (training split) and the CLIP-FD reference of Table 3
# (held-out split). Results: stats/wan_openvid_k<K>_{latent_ms_w2_centred,dinov2_b14}.npz,
#                            stats/wan_openvid_heldout_clip_b16.npz
set -euo pipefail
K=${GRAD_BLOCKS:-1}
D=../wan/data/openvid_cache
PY=/cpfs01/xuehan/envs/wanff/bin/python
mkdir -p stats logs/cvpr27
CUDA_VISIBLE_DEVICES=${GPU_A:-0} PYTHONPATH=. $PY -m wan_ff.ref_stats --data $D/train --out_prefix stats/wan_openvid_k$K \
  --grad_blocks $K > logs/cvpr27/wan_ref_stats.log 2>&1 &
CUDA_VISIBLE_DEVICES=${GPU_B:-1} PYTHONPATH=. $PY -m wan_ff.clip_ref --data $D/heldout \
  --out stats/wan_openvid_heldout_clip_b16.npz > logs/cvpr27/wan_clip_ref.log 2>&1 &
wait
