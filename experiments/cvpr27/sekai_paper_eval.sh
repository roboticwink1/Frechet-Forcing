#!/usr/bin/env bash
# The paper's Sekai evaluation (the authors' scripts/eval_paper_sekai.py) of one checkpoint: their
# 32 held-out clips (assets/sekai_clips_32.json, every 5th of the 156 eval clips), 1789 frames along
# the recorded camera path then other clips' motion to 4001 frames, VGGT turns at frames 893 / 3581.
# Needs weights/vggt/model.pt and third_party/vggt (see .gitignore).
# Usage: GPUS=0,1,2,3 bash experiments/cvpr27/sekai_paper_eval.sh <tag> <checkpoint | directory of saved rollouts>
#   a directory is scored with --videos (LingBot rollouts from lingbot_ff/gen_paper_sekai.py)
# Results: outputs/cvpr27/paper_sekai/<tag>/{results.json,<tag>_rows.pt,eval.log}
set -uo pipefail
export PATH=/cpfs01/xuehan/envs/miniworld/bin:$PATH PYTHONPATH=.
TAG=$1; CKPT=$2
GPUS=${GPUS:-0,1,2,3}
NPROC=$(( $(echo "$GPUS" | tr -cd , | wc -c) + 1 ))
OUT=outputs/cvpr27/paper_sekai/$TAG
CLIPS=$(python -c "import json;print(','.join(str(c['index']) for c in json.load(open('assets/sekai_clips_32.json'))))")
mkdir -p $OUT
if [ -d "$CKPT" ]; then SRC=(--videos "$TAG=$CKPT"); else SRC=(--checkpoints "$TAG=$CKPT"); fi
CUDA_VISIBLE_DEVICES=$GPUS torchrun --nproc_per_node=$NPROC --master_port=${PORT:-29541} scripts/eval_paper_sekai.py \
  "${SRC[@]}" --vae_checkpoint checkpoints/Wan2.2_VAE.pth \
  --data_root data/sekai_split/eval/videos --pose_dir data/sekai_split/eval/poses \
  --wm_model 1B --wm_adaln_mode adaln_lora --resize_h 240 --resize_w 320 \
  --clip_checkpoint weights/vit_base_patch16_clip_224.openai.pth --clip_ref stats/sekai_train_recon_dc4s2.clip_b16.npz \
  --i3d weights/i3d_torchscript.pt --vggt_checkpoint weights/vggt/model.pt --vggt_repo third_party/vggt \
  --clip_ids "$CLIPS" --save_videos 4 --out_dir $OUT > $OUT/eval.log 2>&1
[ -f $OUT/results.json ]
