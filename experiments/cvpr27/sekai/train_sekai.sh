#!/usr/bin/env bash
# MiniWorld-1B Sekai baselines for Table 1 (b) and the Sekai component ablation (Table 5), with the
# recipe of train_droid.sh on the authors' scripts/train_selfroll_sekai.sh (225 steps, 8 clips per
# step, lr 1e-6, same sampler and clips, latent warm-up of 16 batches, no FD weight ramp).
# Usage: GPUS=0,1,2,3 bash experiments/cvpr27/sekai/train_sekai.sh <variant> [extra args]
#   ff       full Fréchet Forcing (L_anc + L_ctx + L_real)
#   no_ctx   L_anc + L_real (same rollout, L_ctx weight 0)
#   no_real  L_anc + L_ctx
#   no_anc   L_ctx + L_real
#   fm_only  generative anchoring only (L_anc)
#   rf       Resampling Forcing: FM after a self-resampled history, anchor_t ~ U(0.3, 0.9)
#   dmd      DMD (self-teacher): frozen base model as real score, critic initialised from it,
#            on the L_ctx rollout (40 chunks, last 8 graded)
# Results: outputs/cvpr27/train_sekai/<variant>/{last.pt,metrics.jsonl,train.log}
set -euo pipefail
VARIANT=$1; shift
GPUS=${GPUS:-0,1,2,3}
NPROC=$(( $(echo "$GPUS" | tr -cd , | wc -c) + 1 ))
CLIPS_PER_STEP=${CLIPS_PER_STEP:-8}
if (( CLIPS_PER_STEP % NPROC )); then
  echo "CLIPS_PER_STEP=$CLIPS_PER_STEP is not divisible by $NPROC GPUs"; exit 1
fi
BATCH=$(( CLIPS_PER_STEP / NPROC ))
OUT=${OUT:-outputs/cvpr27/train_sekai/$VARIANT}
# the authors' Sekai reference statistics (same release as the DROID ones in train_droid.sh)
LAT_STATS=stats/sekai_train_latent_ms_centred_seg16.npz
DINO_STATS=stats/sekai_train_recon_dc4s2.dinov2_b14.npz

ANC=(--fm_weight 1.0)
CTX=(--latent_fd_stats "$LAT_STATS" --latent_fd_weight 1.0 --latent_fd_beta 0.99
     --latent_fd_chunks_min 40 --latent_fd_chunks_max 40
     --latent_fd_grad_chunks 8 --latent_fd_score_chunks 8 --latent_fd_warmup_batches 16 --latent_fd_ramp_steps 0)
REAL=(--fd_stats "$DINO_STATS" --fd_weight 1.0 --fd_beta 0.99
      --fd_decode_chunks 4 --fd_frame_stride 2 --fd_warmup_batches 16)
case $VARIANT in
  ff)      TERMS=("${ANC[@]}" "${CTX[@]}" "${REAL[@]}") ;;
  no_ctx)  TERMS=("${ANC[@]}" "${CTX[@]}" "${REAL[@]}" --latent_fd_weight 0.0) ;;
  no_real) TERMS=("${ANC[@]}" "${CTX[@]}") ;;
  no_anc)  TERMS=(--fm_weight 0.0 "${CTX[@]}" "${REAL[@]}") ;;
  fm_only) TERMS=("${ANC[@]}") ;;
  rf)      TERMS=("${ANC[@]}" --gt_adjacent_chunks 0 --anchor_t 0.3 --anchor_t_max 0.9) ;;
  dmd)     TERMS=(--fm_weight 0.0 --dmd_weight 1.0 --dmd_chunks 40 --dmd_grad_chunks 8) ;;
  *) echo "unknown variant $VARIANT"; exit 1 ;;
esac

mkdir -p "$OUT"
CUDA_VISIBLE_DEVICES=$GPUS PYTHONPATH=. torchrun --nproc_per_node="$NPROC" \
  --master_port=${PORT:-29512} -m miniworld.posttrain.train_selfroll \
  --dataset sekai --data_root data/sekai_split/train/videos --pose_dir data/sekai_split/train/poses \
  --teacher_checkpoint checkpoints/miniworld1b_sekai_base.pt \
  --vae_checkpoint checkpoints/Wan2.2_VAE.pth \
  --output_dir "$OUT" --metrics_jsonl "$OUT/metrics.jsonl" \
  --wm_model 1B --wm_adaln_mode adaln_lora --wm_use_checkpoint \
  --resize_h 240 --resize_w 320 --latent_frames 96 \
  --self_chunks_min 1 --self_chunks_max 40 --sup_chunks 4 \
  --history_mode anchored --anchor_t 0.7 --anchor_steps 4 --anchor_grid ladder --anchor_rollout staircase \
  --gt_history_prob 0.0 --gt_adjacent_chunks 1 \
  "${TERMS[@]}" \
  --probe_chunks 44 --probe_every 50 --manifold_probe 0 --image_log_every 0 \
  --ladder_steps 8 --ladder_ar_step 1 \
  --stream_inflight_chunks 8 --stream_max_cache_chunks 24 --stream_sink_size 1 \
  --batch_size "$BATCH" --lr 1e-6 --lr_warmup_steps 100 \
  --steps ${STEPS:-225} --log_every 1 --save_every ${SAVE_EVERY:-75} \
  "$@" 2>&1 | grep --line-buffered -v -i warn | tee -a "$OUT/train.log"
