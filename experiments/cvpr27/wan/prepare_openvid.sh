#!/usr/bin/env bash
# Cache Wan2.1 latents + caption embeddings of long OpenVid-1M clips (train / held-out split
# by source video). Usage: GPUS="0 1" bash experiments/cvpr27/wan/prepare_openvid.sh <zip> [<zip> ...]
# Results: ../wan/data/openvid_cache/{train,heldout}/*.pt, logs in the same folder
set -euo pipefail
GPUS=(${GPUS:-0 1})
OUT=${OUT:-../wan/data/openvid_cache}
mkdir -p "$OUT"
n=${#GPUS[@]}
for k in $(seq 0 $((n - 1))); do
  CUDA_VISIBLE_DEVICES=${GPUS[$k]} PYTHONPATH=. /cpfs01/xuehan/envs/wanff/bin/python -m wan_ff.prepare_openvid \
    --csv ../wan/data/openvid_raw/data/train/OpenVid-1M.csv --zips "$@" --out "$OUT" \
    --latents 42 --seconds 11 --max_clips ${MAX_CLIPS:-4000} --shard $k --num_shards $n \
    > "$OUT/prepare_shard$k.log" 2>&1 &
done
wait
# The source-video split leaves few held-out clips among the first clips (sources cluster), so
# EXTRA_HELDOUT=<n> adds n clips from the remaining long clips whose source is not in train.
