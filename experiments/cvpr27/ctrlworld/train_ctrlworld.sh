#!/usr/bin/env bash
# Post-training of Ctrl-World (DROID, SVD 50-step EDM, not distilled) with ctrlworld_ff/train.py.
# Usage: GPUS=0,1 bash experiments/cvpr27/ctrlworld/train_ctrlworld.sh <variant> [extra args]
#   ff       Fréchet Forcing (L_anc + L_ctx + L_real), L_ctx centred on the real frames
#   fm_only  generative anchoring only: same episodes, history and schedule, no FD terms
#   rf       Resampling Forcing: denoising loss after a history re-rendered from anchor_t ~ U(0.3, 0.9), not ending on real
#   ff_noanc L_ctx + L_real only (ablation)
# Rollouts of 10-40 calls (8-32 s at 5 Hz) with 10 sampler steps; one episode per GPU; L_ctx and
# L_real on the 4 new frames of the last call. Fixed step count, no checkpoint selection.
# Results: outputs/cvpr27/train_ctrlworld/<variant>/{last.pt,step_*.pt,metrics.jsonl,train.log}
set -euo pipefail
VARIANT=$1; shift
GPUS=${GPUS:-0,1,2,3}
NPROC=$(( $(echo "$GPUS" | tr -cd , | wc -c) + 1 ))
OUT=${OUT:-outputs/cvpr27/train_ctrlworld/$VARIANT}
STATS=${STATS:-stats/ctrlworld_droid}
case $VARIANT in
  ff|ff_noanc) TERMS=(--latent_stats ${STATS}_latent_ms_w2_centred.npz --dino_stats ${STATS}_dinov2_b14.npz) ;;&
  ff_noanc) TERMS+=(--fm_weight 0) ;;
  ff) ;;
  fm_only) TERMS=() ;;
  rf)      TERMS=(--anchor_t 0.3 --anchor_t_max 0.9 --no-anchor_end_on_real) ;;
  *) echo "unknown variant $VARIANT"; exit 1 ;;
esac
mkdir -p "$OUT"
CUDA_VISIBLE_DEVICES=$GPUS PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /cpfs01/xuehan/envs/ctrlworld/bin/python -m torch.distributed.run --nproc_per_node=$NPROC --master_port=${PORT:-29701} \
  -m ctrlworld_ff.train --data ../ctrl-world/data/droid_train --out "$OUT" \
  --roll_calls 40 --roll_calls_min 10 --roll_steps 10 --anchor_calls 8 \
  --steps ${STEPS:-300} --save_every ${SAVE_EVERY:-75} "${TERMS[@]}" "$@" 2>&1 | grep --line-buffered -v -i "warn\|NCCL INFO\|it/s\]\|Expected types\|replace the unet" | tee -a "$OUT/train.log"
