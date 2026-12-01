#!/usr/bin/env bash
# The paper's DROID evaluation (the authors' scripts/eval_paper_droid.py on their 32 episodes,
# assets/droid_episodes_32.json) of one checkpoint.
# Usage: [WM_MODEL=0.5B] GPUS=0,1,2,3 bash experiments/cvpr27/droid_paper_eval.sh <tag> <checkpoint>
# Results: outputs/cvpr27/paper_droid/<tag>/{results.json,<tag>_rows.pt,eval.log}
set -uo pipefail
export PATH=/cpfs01/xuehan/envs/miniworld/bin:$PATH PYTHONPATH=.
TAG=$1; CKPT=$2
GPUS=${GPUS:-0,1,2,3}
NPROC=$(( $(echo "$GPUS" | tr -cd , | wc -c) + 1 ))
OUT=outputs/cvpr27/paper_droid/$TAG
mkdir -p $OUT
CUDA_VISIBLE_DEVICES=$GPUS torchrun --nproc_per_node=$NPROC --master_port=${PORT:-29521} scripts/eval_paper_droid.py \
  --checkpoints "$TAG=$CKPT" --vae_checkpoint checkpoints/Wan2.2_VAE.pth --data_root data/droid \
  --wm_model ${WM_MODEL:-1B} --wm_adaln_mode adaln_lora --resize_h 240 --resize_w 320 \
  --clip_checkpoint weights/vit_base_patch16_clip_224.openai.pth --i3d weights/i3d_torchscript.pt \
  --episodes_file assets/droid_episodes_32.json --save_videos 4 --out_dir $OUT > $OUT/eval.log 2>&1
[ -f $OUT/results.json ]
