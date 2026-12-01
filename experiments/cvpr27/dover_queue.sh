#!/usr/bin/env bash
# DOVER column of Table 1 (user, 10-29: first after the DROID ablation queue). Re-runs the authors'
# DROID and Sekai protocols (same episodes / clips and seed) saving all 32 rollouts (the paper evals
# keep 4), then scores DOVER in the frame bins 1-253, 1021-1789 and 3001-4001
# (scripts/eval/miniworld_dover.py). Sekai skips the VGGT turn branches, which DOVER does not need.
# The saved rollouts are also the pool for the human study.
# Log: outputs/cvpr27/droid_pipeline.log; results: outputs/cvpr27/videos/{droid,sekai}/dover.json
set -uo pipefail
export PATH=/cpfs01/xuehan/envs/miniworld/bin:$PATH PYTHONPATH=.
LOG=outputs/cvpr27/droid_pipeline.log
say() { echo "[$(date '+%m-%d %H:%M')] $*" >> "$LOG"; }
V=outputs/cvpr27/videos
declare -A DROID=([base]=checkpoints/MiniWorld_1b_droid.pt [ff]=checkpoints/miniworld1b_droid_frechet_forcing.pt
                  [fm_only]=outputs/cvpr27/train_droid/fm_only/last.pt [rf]=outputs/cvpr27/train_droid/rf/last.pt
                  [dmd]=outputs/cvpr27/train_droid/dmd/last.pt)
declare -A SEKAI=([base]=checkpoints/miniworld1b_sekai_base.pt [ff]=checkpoints/miniworld1b_sekai_frechet_forcing.pt
                  [fm_only]=outputs/cvpr27/train_sekai/fm_only/last.pt [rf]=outputs/cvpr27/train_sekai/rf/last.pt
                  [dmd]=outputs/cvpr27/train_sekai/dmd/last.pt)
TAGS=(base ff fm_only rf dmd)
SEKAI_CLIPS=$(python -c "import json;print(','.join(str(c['index']) for c in json.load(open('assets/sekai_clips_32.json'))))")

seen=$(grep -c "DROID queue done (no_ctx" $LOG)
until [ $(grep -c "DROID queue done (no_ctx" $LOG) -gt $seen ]; do sleep 60; done
exec 8> outputs/cvpr27/.train.lock
flock 8
say "MiniWorld DOVER export start"
for t in "${TAGS[@]}"; do
  out=$V/droid/$t; mkdir -p $out
  [ $(ls $out/*.mp4 2>/dev/null | wc -l) -ge 32 ] || CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=29561 \
    scripts/eval_paper_droid.py --checkpoints "$t=${DROID[$t]}" --vae_checkpoint checkpoints/Wan2.2_VAE.pth \
    --data_root data/droid --wm_model 1B --wm_adaln_mode adaln_lora --resize_h 240 --resize_w 320 \
    --clip_checkpoint weights/vit_base_patch16_clip_224.openai.pth --i3d weights/i3d_torchscript.pt \
    --episodes_file assets/droid_episodes_32.json --save_videos 32 --out_dir $out > $out/eval.log 2>&1
  say "DOVER export droid $t: $(ls $out/*.mp4 2>/dev/null | wc -l) videos"
done
CUDA_VISIBLE_DEVICES=0 /cpfs01/xuehan/envs/wanff/bin/python scripts/eval/miniworld_dover.py \
  --videos $(for t in "${TAGS[@]}"; do echo -n "$t=$V/droid/$t "; done) --split --gt --fps 15 \
  --out $V/droid/dover.json > $V/droid/dover.log 2>&1 && say "DOVER droid done" || say "DOVER droid FAILED"
for t in "${TAGS[@]}"; do
  out=$V/sekai/$t; mkdir -p $out
  [ $(ls $out/*.mp4 2>/dev/null | wc -l) -ge 32 ] || CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=29562 \
    scripts/eval_paper_sekai.py --checkpoints "$t=${SEKAI[$t]}" --vae_checkpoint checkpoints/Wan2.2_VAE.pth \
    --data_root data/sekai_split/eval/videos --pose_dir data/sekai_split/eval/poses \
    --wm_model 1B --wm_adaln_mode adaln_lora --resize_h 240 --resize_w 320 \
    --clip_checkpoint weights/vit_base_patch16_clip_224.openai.pth --clip_ref stats/sekai_train_recon_dc4s2.clip_b16.npz \
    --i3d weights/i3d_torchscript.pt --clip_ids "$SEKAI_CLIPS" --save_videos 32 --out_dir $out > $out/eval.log 2>&1
  say "DOVER export sekai $t: $(ls $out/*.mp4 2>/dev/null | wc -l) videos"
done
CUDA_VISIBLE_DEVICES=0 /cpfs01/xuehan/envs/wanff/bin/python scripts/eval/miniworld_dover.py \
  --videos $(for t in "${TAGS[@]}"; do echo -n "$t=$V/sekai/$t "; done) --fps 16 \
  --out $V/sekai/dover.json > $V/sekai/dover.log 2>&1 && say "DOVER sekai done" || say "DOVER sekai FAILED"
flock -u 8
say "MiniWorld DOVER done"
