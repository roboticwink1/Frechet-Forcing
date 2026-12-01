#!/usr/bin/env bash
# Table 3 pipeline (Wan2.1-T2V-1.3B), started after the OpenVid preprocessing:
#   1. drop unreadable cache files (from interrupted writes)
#   2. reference statistics (train split) and CLIP-FD reference (held-out split)
#   3. train SF + FF, then SF + FM-only, up to 600 steps each (one training at a time: shared lock with
#      DROID; the Self Forcing generation is paused during training to free memory), and pick the
#      checkpoint on validation prompts (select_ckpt.sh)
#   4. generation: SF + FF and Self Forcing at 240 s, SF + FM-only, LongLive and CausVid at 60 s
#   5. metrics for every method
# Log: outputs/cvpr27/wan_pipeline.log
set -uo pipefail
export PATH=/cpfs01/xuehan/envs/wanff/bin:$PATH PYTHONPATH=.
LOG=outputs/cvpr27/wan_pipeline.log
say() { echo "[$(date '+%m-%d %H:%M')] $*" | tee -a "$LOG"; }
running() { ps -u "$USER" -o args | grep -q -- "$1"; }
D=../wan/data/openvid_cache

say "wan pipeline start"
while running "[w]an_ff.prepare_openvid"; do sleep 60; done
python - <<'PY' >> "$LOG" 2>&1
import torch, glob, os
bad = 0
for p in glob.glob("../wan/data/openvid_cache/*/*.pt"):
    try:
        d = torch.load(p)
        assert d["latents"].shape[0] >= 42 and "prompt_embeds" in d
    except Exception:
        os.remove(p); bad += 1
print("removed", bad, "unreadable cache files")
# held-out clips must not share a source video with training clips
src = lambda p: os.path.basename(p).rsplit("_", 2)[0]
train = {src(p) for p in glob.glob("../wan/data/openvid_cache/train/*.pt")}
leak = [p for p in glob.glob("../wan/data/openvid_cache/heldout/*.pt") if src(p) in train]
for p in leak:
    os.remove(p)
print("removed", len(leak), "held-out clips whose source video is in train")
PY
say "cache: $(ls $D/train | wc -l) train / $(ls $D/heldout | wc -l) held-out clips"

bash experiments/cvpr27/wan/ref_stats.sh
say "reference statistics done"; tail -n 1 logs/cvpr27/wan_ref_stats.log logs/cvpr27/wan_clip_ref.log >> "$LOG"

pause_gen() {  # the seeded generator resumes later from the finished videos
  bash experiments/cvpr27/wan/pause_generation.sh
}
while running "[r]olling_forcing_dmd.yaml"; do sleep 60; done  # its own script cannot resume
for v in ff fm_only; do
  say "train $v: waiting for the training lock"
  exec 8> outputs/cvpr27/.train.lock
  flock 8
  pause_gen
  say "train $v start"
  GPUS=0,1,2,3 bash experiments/cvpr27/wan/train_sf.sh $v > /dev/null 2>&1
  flock -u 8
  if [ -f outputs/cvpr27/train_wan/$v/last.pt ]; then say "train $v done"; else say "train $v FAILED"; continue; fi
  bash experiments/cvpr27/wan/select_ckpt.sh $v >> "$LOG" 2>&1
  say "checkpoint selected for $v: $(python -c "import json;print(json.load(open('outputs/cvpr27/train_wan/$v/selected.json'))['selected_step'])")"
done

gen() { local port=$1; shift; GPUS=0,1,2,3 PORT=$port bash experiments/cvpr27/wan/gen_streaming.sh "$@" > /dev/null 2>&1; }
[ -f outputs/cvpr27/train_wan/ff/selected.pt ] && gen 29691 sf_ff 960 outputs/cvpr27/train_wan/ff/selected.pt
say "SF+FF 240 s generated"
gen 29692 self_forcing 960
say "Self Forcing 240 s generated"
[ -f outputs/cvpr27/train_wan/fm_only/selected.pt ] && gen 29693 sf_fm_only 240 outputs/cvpr27/train_wan/fm_only/selected.pt
gen 29694 longlive 240
GPUS="0 1 2 3" bash experiments/cvpr27/wan/gen_causvid.sh 14 > /dev/null 2>&1
say "60 s baselines generated"

for d in sf_ff/960lat self_forcing/960lat sf_fm_only/240lat longlive/240lat rolling_forcing/240lat causvid/14roll; do
  [ -d outputs/cvpr27/wan_t2v/$d ] || continue
  H=5,60,240; case $d in *960lat) ;; *) H=5,60 ;; esac
  CUDA_VISIBLE_DEVICES=${METRIC_GPU:-0} python scripts/eval/wan_t2v_metrics.py --video_dir outputs/cvpr27/wan_t2v/$d \
    --horizons $H --clip_ref stats/wan_openvid_heldout_clip_b16.npz \
    --dover_weights ../wan/weights/DOVER/DOVER.pth --vbench > outputs/cvpr27/wan_t2v/$d/metrics.log 2>&1
  say "metrics $d done"
done
say "wan pipeline done"
