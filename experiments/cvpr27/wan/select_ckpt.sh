#!/usr/bin/env bash
# Checkpoint selection for Table 3 on VALIDATION prompts (16 MovieGenBench prompts disjoint from
# the 64 test prompts): 60 s rollouts of each candidate step and of Self Forcing.
# Rule: lowest CLIP-FD at 60 s among checkpoints whose 5 s DOVER is within 2 % of Self Forcing's.
# Usage: bash experiments/cvpr27/wan/select_ckpt.sh <variant> [steps...]   (default 150 300 450 600)
# Results: outputs/cvpr27/wan_val/<variant>_s<step>/, outputs/cvpr27/train_wan/<variant>/selected.{json,pt}
set -euo pipefail
V=$1; shift
STEPS=("${@:-150 300 450 600}"); STEPS=(${STEPS[@]})
VAL=$(pwd)/assets/eval_splits/moviegen_val16_extended.txt
PY=/cpfs01/xuehan/envs/wanff/bin/python
metrics() {
  CUDA_VISIBLE_DEVICES=${METRIC_GPU:-0} PYTHONPATH=. $PY scripts/eval/wan_t2v_metrics.py --video_dir "$1" \
    --horizons 5,60 --num_prompts 16 --clip_ref stats/wan_openvid_heldout_clip_b16.npz \
    --dover_weights ../wan/weights/DOVER/DOVER.pth > "$1/metrics.log" 2>&1
}
run() {  # tag method [ckpt]
  local dir=outputs/cvpr27/wan_t2v/$1/240lat
  [ -f "$dir/metrics.json" ] && return
  TAG=$1 PROMPTS=$VAL GPUS=${GPUS:-0,1,2,3} PORT=29701 bash experiments/cvpr27/wan/gen_streaming.sh "$2" 240 ${3:-} > /dev/null 2>&1
  metrics "$dir/videos"; cp "$dir/videos/metrics.json" "$dir/metrics.json"
}
run wan_val/self_forcing self_forcing
for s in "${STEPS[@]}"; do
  run wan_val/${V}_s$s sf_$V outputs/cvpr27/train_wan/$V/step_$(printf %05d $s).pt
done
$PY - "$V" "${STEPS[@]}" <<'PY'
import json, os, sys
v, steps = sys.argv[1], [int(s) for s in sys.argv[2:]]
load = lambda t: json.load(open(f"outputs/cvpr27/wan_t2v/wan_val/{t}/240lat/metrics.json"))["horizons"]
base = load("self_forcing")
rows = {s: load(f"{v}_s{s}") for s in steps}
ok = {s: r for s, r in rows.items() if r["5s"]["dover"] >= 0.98 * base["5s"]["dover"]}
pick = min(ok or rows, key=lambda s: rows[s]["60s"]["clip_fd"])
rec = {"selected_step": pick, "rule": "min 60 s CLIP-FD s.t. 5 s DOVER >= 0.98 x Self Forcing (validation prompts)",
       "self_forcing": base, "candidates": rows, "dover_constraint_met": sorted(ok)}
out = f"outputs/cvpr27/train_wan/{v}"
json.dump(rec, open(f"{out}/selected.json", "w"), indent=2)
link = f"{out}/selected.pt"
if os.path.lexists(link):
    os.remove(link)
os.symlink(f"step_{pick:05d}.pt", link)
print(json.dumps({"selected_step": pick, **{s: (r["60s"]["clip_fd"], r["5s"]["dover"]) for s, r in rows.items()}}))
PY
