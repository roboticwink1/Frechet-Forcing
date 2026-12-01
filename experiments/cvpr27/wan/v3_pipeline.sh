#!/usr/bin/env bash
# Wan v3 (Table 3): Fréchet Forcing in place of the DMD stage of Self Forcing. Same initialisation
# as Self Forcing (its ODE-regression checkpoint ode_init.pt), so that Self Forcing (= ode_init + DMD
# with a teacher) and ode_init + FF (no teacher) differ only in the self-rollout stage.
#   1. train ode_ff (train_sf.sh), up to $STEPS steps, resumed after a crash
#   2. pick the checkpoint on the validation prompts (select_ckpt.sh, same rule as before)
#   3. 240 s rollouts on the OpenVid held-out captions and on MovieGen: ode_ff and ode_init
#   4. the generative-anchoring-only control ode_fm_only (train, select, 60 s rollouts)
#   5. 60 s OpenVid held-out rollouts of the other baselines (indomain_baselines.sh)
#   6. metrics, then the GPUs go back to the DROID queue ($DROID_AFTER)
# Log: outputs/cvpr27/wan_pipeline.log
set -uo pipefail
export PATH=/cpfs01/xuehan/envs/wanff/bin:$PATH PYTHONPATH=.
LOG=outputs/cvpr27/wan_pipeline.log
say() { echo "[$(date '+%m-%d %H:%M')] $*" | tee -a "$LOG"; }
STEPS=${STEPS:-1500}
OPENVID=$(pwd)/assets/eval_splits/openvid_heldout_64.txt
ODE=wan_models/Self-Forcing/checkpoints/ode_init.pt

exec 8> outputs/cvpr27/.train.lock
flock 8
train() {  # $1 = variant; up to 3 attempts, each resuming from the last step_*.pt
  for attempt in 1 2 3; do
    say "train $1 start (attempt $attempt, $STEPS steps)"
    DECODE=2 STEPS=$STEPS SAVE_EVERY=150 GPUS=0,1,2,3 bash experiments/cvpr27/wan/train_sf.sh $1 > /dev/null 2>&1
    [ -f outputs/cvpr27/train_wan/$1/last.pt ] && { say "train $1 done"; return 0; }
  done
  say "train $1 FAILED"; return 1
}
select_ckpt() {  # $1 = variant
  bash experiments/cvpr27/wan/select_ckpt.sh $1 $(seq 300 300 "$STEPS") >> "$LOG" 2>&1
  say "checkpoint selected for $1: $(python -c "import json;print(json.load(open('outputs/cvpr27/train_wan/$1/selected.json'))['selected_step'])")"
}
gen() {  # tag method latents ckpt [prompts]
  TAG=$1 PROMPTS=${5:-} GPUS=0,1,2,3 PORT=29696 bash experiments/cvpr27/wan/gen_streaming.sh $2 $3 $4 > /dev/null 2>&1
  say "generated $1/$3lat"
}
M="python scripts/eval/wan_t2v_metrics.py --clip_ref stats/wan_openvid_heldout_clip_b16.npz --dover_weights ../wan/weights/DOVER/DOVER.pth"
metrics() {  # dir horizons [extra]
  CUDA_VISIBLE_DEVICES=${METRIC_GPU:-1} $M --video_dir $1 --horizons $2 ${3:-} > $1/metrics.log 2>&1
  say "metrics $1 done"
}

W=outputs/cvpr27/wan_t2v
train ode_ff && select_ckpt ode_ff
FF=outputs/cvpr27/train_wan/ode_ff/selected.pt
if [ -f $FF ]; then  # the in-domain result decides the story: score it while the rest generates
  gen wan_openvid/sf_ode_ff sf_ode_ff 960 $FF $OPENVID
  metrics $W/wan_openvid/sf_ode_ff/960lat 5,60,240 &
  gen sf_ode_ff sf_ode_ff 960 $FF
fi
gen wan_openvid/ode_init ode_init 960 $ODE $OPENVID
metrics $W/wan_openvid/ode_init/960lat 5,60,240 &
gen ode_init ode_init 960 $ODE
train ode_fm_only && select_ckpt ode_fm_only
FM=outputs/cvpr27/train_wan/ode_fm_only/selected.pt
if [ -f $FM ]; then
  gen wan_openvid/sf_ode_fm_only sf_ode_fm_only 240 $FM $OPENVID
  gen sf_ode_fm_only sf_ode_fm_only 240 $FM
fi
flock -u 8
SKIP_WAIT=1 bash experiments/cvpr27/wan/indomain_baselines.sh
wait

[ -n "${DROID_AFTER:-}" ] && setsid nohup bash experiments/cvpr27/droid_train_eval.sh $DROID_AFTER > /dev/null 2>&1 < /dev/null &
[ -d $W/wan_openvid/sf_ode_fm_only/240lat ] && metrics $W/wan_openvid/sf_ode_fm_only/240lat 5,60
for d in sf_ode_ff/960lat ode_init/960lat; do [ -d $W/$d ] && metrics $W/$d 5,60,240 --vbench; done
[ -d $W/sf_ode_fm_only/240lat ] && metrics $W/sf_ode_fm_only/240lat 5,60 --vbench
say "v3 pipeline done"
