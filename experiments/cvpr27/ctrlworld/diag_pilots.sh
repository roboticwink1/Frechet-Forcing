#!/usr/bin/env bash
# Ctrl-World diagnosis after the failed FF pilot (user, 10-28: after the MiniWorld Sekai baselines,
# before the DROID ablations). Two 100-step pilots in parallel, 2 GPUs each:
#   fm_v2  FM-only (L_anc alone): does the training path itself degrade the model?
#   ff_v2  FF on MiniWorld's recipe: no lr warm-up, fixed 40-call rollouts, the last 2 calls graded,
#          per-view DINOv2 statistics, statistics of 1000 episodes (stats/ctrlworld_droid_g2_*)
# then 600-frame rollouts of the two pilot episodes and the paired comparison with the base and
# the first pilot. The DROID queue that sf_long_pipeline.sh starts is stopped while it waits for
# the lock (it has not run anything) and restarted here afterwards with the same runs.
# Log: outputs/cvpr27/wan_pipeline.log; results: outputs/cvpr27/ctrlworld/diag_eval/summary.txt
set -uo pipefail
LOG=outputs/cvpr27/wan_pipeline.log
say() { echo "[$(date '+%m-%d %H:%M')] $*" >> "$LOG"; }
DROID_RUNS="no_real no_ctx no_anc ff_retrain:ff"
CPY=/cpfs01/xuehan/envs/ctrlworld/bin/python
T=outputs/cvpr27/train_ctrlworld
C=outputs/cvpr27/ctrlworld
S=stats/ctrlworld_droid_g2
E=assets/ctrlworld_pilot_episodes.json

# 1. hold the DROID queue back: stop it while it is still waiting for the lock
until pgrep -u xuehan -f "[d]roid_train_eval.sh $DROID_RUNS" > /dev/null; do sleep 30; done
sleep 5
DQ=$(pgrep -u xuehan -f "[d]roid_train_eval.sh $DROID_RUNS")
if grep -q "train no_real start" <(tail -n 3 outputs/cvpr27/droid_pipeline.log); then
  say "Ctrl-World diagnosis: the DROID queue had already started, diagnosis not run"; exit 1
fi
pkill -P $(echo $DQ | tr ' ' ',') 2>/dev/null; kill $DQ
say "Ctrl-World diagnosis: DROID queue held back until the diagnosis is done"

# 2. after the Sekai baselines
until grep -q "MiniWorld Sekai baselines done" "$LOG"; do sleep 60; done
exec 8> outputs/cvpr27/.train.lock
flock 8
say "Ctrl-World diagnosis pilots start (fm_v2, ff_v2)"
run() {  # tag gpus port variant args...
  local tag=$1 gpus=$2 port=$3 variant=$4; shift 4
  GPUS=$gpus PORT=$port OUT=$T/$tag STEPS=100 SAVE_EVERY=100 bash experiments/cvpr27/ctrlworld/train_ctrlworld.sh $variant \
    --lr_warmup_steps 0 "$@" > /dev/null 2>&1
}
DINO=(--dino_stats ${S}_dinov2_b14_ext1.npz ${S}_dinov2_b14_ext2.npz ${S}_dinov2_b14_wrist.npz)
run fm_v2 0,1 29702 fm_only &
( run ff_v2 2,3 29703 ff "${DINO[@]}" --latent_stats ${S}_latent_ms_w2_centred.npz --grad_calls 2 --roll_calls_min 0
  if [ ! -f $T/ff_v2/last.pt ]; then  # e.g. out of memory with 2 graded calls: the rest of the recipe, 1 graded call
    say "Ctrl-World ff_v2 failed with 2 graded calls, retrying with 1 (statistics of 1000 episodes, span 4)"
    rm -rf $T/ff_v2
    run ff_v2 2,3 29703 ff --dino_stats stats/ctrlworld_droid_dinov2_b14.npz --roll_calls_min 0
  fi ) &
wait
gen() {  # tag gpu-pair
  for s in 0 1; do
    CUDA_VISIBLE_DEVICES=$(( $2 + s )) PYTHONPATH=. $CPY -m ctrlworld_ff.gen_droid --ckpt $T/$1/last.pt --out $C/$1_600 \
      --episodes $E --max_frames 600 --shard $s --num_shards 2 > $C/$1_600_$s.log 2>&1 &
  done
}
VIDEOS=(base=$C/base_drift pilot_ff=$C/pilot_ff_600)
for tag in fm_v2 ff_v2; do
  if [ -f $T/$tag/last.pt ]; then VIDEOS+=($tag=$C/${tag}_600); else say "Ctrl-World diagnosis: train $tag FAILED"; fi
done
[ -f $T/fm_v2/last.pt ] && gen fm_v2 0
[ -f $T/ff_v2/last.pt ] && gen ff_v2 2
wait
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. $CPY scripts/eval_ctrlworld_droid.py --videos "${VIDEOS[@]}" --episodes $E \
  --bins 1,84,170,340,600 --out_dir $C/diag_eval > $C/diag_eval.log 2>&1 \
  && say "Ctrl-World diagnosis done" || say "Ctrl-World diagnosis eval FAILED"
flock -u 8
setsid nohup bash experiments/cvpr27/droid_train_eval.sh $DROID_RUNS > /dev/null 2>&1 < /dev/null &
say "DROID queue restarted ($DROID_RUNS)"
