#!/usr/bin/env bash
# Post-training of LingBot-World 2.0 1.3B causal-fast on Sekai (lingbot_ff/train.py).
# Usage: GPUS=0,1,2,3 bash experiments/cvpr27/lingbot/train_lingbot.sh <variant> [extra args]
#   ff       Fréchet Forcing (L_anc + L_ctx + L_real), L_ctx centred on the real clip
#   fm_only  generative anchoring only: same clips, history and schedule, no FD terms
#   ff_noanc   L_ctx + L_real only (the x0-MSE anchor blurs the distilled 4-step sampler, results 5.1)
#   ff_anc01   FF with the anchor weighted 0.1
#   ff_anclow  FF with the anchor loss only at the lowest-noise rung (sigma 0.625), where the
#              x0 target is least ambiguous; ff_anc001  FF with the anchor weighted 0.01
#   ctx_only   L_ctx alone, real_only  L_real alone (appendix ablation of the two FD terms)
#   rf       Resampling Forcing: FM after a history re-rendered from anchor_t ~ U(0.3, 0.9), not ending on real
#   dmd      DMD (self-teacher): real score = frozen base, critic initialised from it, on the rollout's graded block
# Rollouts of 10-40 blocks (7-30 s): LingBot's drift settles within ~16 s (experiments-results.md, 5).
# Recipe deviations from MiniWorld (memory): one clip per GPU (4 per step), L_ctx on the last block
# (3 latents), L_real on the last 2 latents. Fixed step count, no checkpoint selection.
# Results: outputs/cvpr27/train_lingbot/<variant>/{last.pt,step_*.pt,metrics.jsonl,train.log}
set -euo pipefail
VARIANT=$1; shift
GPUS=${GPUS:-0,1,2,3}
NPROC=$(( $(echo "$GPUS" | tr -cd , | wc -c) + 1 ))
OUT=${OUT:-outputs/cvpr27/train_lingbot/$VARIANT}
W=../lingbot/weights
case $VARIANT in
  ff|ff_noanc|ff_anc01|ff_anclow|ff_anc001) TERMS=(--latent_stats stats/lingbot_sekai_k1_latent_ms_w2_centred.npz --dino_stats stats/lingbot_sekai_k1_dinov2_b14.npz) ;;&
  ff_noanc) TERMS+=(--fm_weight 0) ;;
  ff_anc01) TERMS+=(--fm_weight 0.1) ;;
  ff_anclow) TERMS+=(--anchor_rungs 3) ;;
  ff_anc001) TERMS+=(--fm_weight 0.01) ;;
  ff) ;;
  fm_only) TERMS=() ;;
  ctx_only)  TERMS=(--fm_weight 0 --latent_stats stats/lingbot_sekai_k1_latent_ms_w2_centred.npz) ;;
  real_only) TERMS=(--fm_weight 0 --dino_stats stats/lingbot_sekai_k1_dinov2_b14.npz) ;;
  rf)      TERMS=(--anchor_t 0.3 --anchor_t_max 0.9 --no-anchor_end_on_real) ;;
  dmd)     TERMS=(--fm_weight 0 --dmd_weight 1) ;;
  *) echo "unknown variant $VARIANT"; exit 1 ;;
esac
mkdir -p "$OUT"
CUDA_VISIBLE_DEVICES=$GPUS PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /cpfs01/xuehan/envs/wanff/bin/python -m torch.distributed.run --nproc_per_node=$NPROC --master_port=${PORT:-29691} \
  -m lingbot_ff.train --data ../lingbot/data/sekai_train --init $W/lingbot-world-v2-1.3b-causal-fast \
  --vae $W/lingbot-world-v2-14b-causal-fast/Wan2.1_VAE.pth --out "$OUT" \
  --grad_blocks 1 --decode_warm 2 --decode_latents 2 --roll_blocks 40 --roll_blocks_min 10 --anchor_max_blocks 40 \
  --steps ${STEPS:-300} --save_every ${SAVE_EVERY:-75} "${TERMS[@]}" "$@" 2>&1 | grep --line-buffered -v -i "warn\|NCCL INFO" | tee -a "$OUT/train.log"
