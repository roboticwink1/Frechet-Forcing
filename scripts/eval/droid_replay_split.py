"""Temporary DROID replay evaluation split (until the authors' 481 -> 32 list is available).

Base: the 32 evenly spaced episodes of the first reversible held-out pool (episode >= 55000,
240-600 frames, task-text filter as first released). Every base episode that fails the
current filter in ``miniworld.eval.droid_replay`` or the manual exclusion list is replaced by
the next eligible pool episode, which keeps already generated rollouts valid.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from miniworld.eval.droid_replay import IRREVERSIBLE, is_reversible

# The 32 episodes of the first release of the split (evenly spaced over its 507-episode pool).
BASE = [
    55002, 55064, 55113, 55199, 55276, 55366, 55444, 55511, 55571, 55683, 55754, 55815, 55909, 56028,
    56124, 56205, 56290, 56398, 56499, 56565, 56657, 56744, 56829, 56972, 57050, 57108, 57218, 57310,
    57395, 57477, 57558, 57669,
]

# Judged by reading every task; the regex alone cannot be trusted.
MANUAL_EXCLUSIONS = {
    55511: "deformable (shorts into a laundry bag)",
    55571: "deformable (jersey over a bottle)",
    56565: "deformable (plastic bag)",
    57108: "drop into a bin on the floor",
    57395: "scrubbing (wiping)",
    55064: "deformable (plush toy)",
    55366: "deformable (pillow)",
    57310: "deformable (plush toy)",
    57479: "deformable (plush toys)",
    55200: "sticky tape",
    55683: "deformable (snack packets)",
    55069: "plugging into an extension cord (deformable cable)",
}

KEEP_NOTE = (
    "Rigid pick-and-place into containers or onto other objects (e.g. 55444, 56499, 57558, 57669, "
    "55575; block stacking 56028) is kept: played backwards it is again a rigid pick-and-place."
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_root", default="data/droid")
    p.add_argument("--out", default="assets/eval_splits/droid_replay_32.json")
    args = p.parse_args()

    eps = {}
    with open(Path(args.data_root) / "meta" / "episodes.jsonl") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                eps[int(rec["episode_index"])] = rec

    def eligible(e: int) -> bool:
        r = eps[e]
        return (
            e >= 55000 and r.get("success", True) and 240 <= int(r["length"]) <= 600
            and is_reversible(r["tasks"]) and e not in MANUAL_EXCLUSIONS
        )

    pool = sorted(e for e in eps if eligible(e))
    chosen, replaced = [], []
    for ep in BASE:
        if eligible(ep):
            chosen.append(ep)
            continue
        nxt = next(e for e in pool if e > ep and e not in BASE and e not in chosen)
        replaced.append({
            "removed": ep, "reason": MANUAL_EXCLUSIONS.get(ep, "fails task filter"),
            "task": eps[ep]["tasks"][0], "replacement": nxt, "replacement_task": eps[nxt]["tasks"][0],
        })
        chosen.append(nxt)
    assert len(set(chosen)) == len(BASE)

    out = {
        "source": "TEMPORARY split (authors' 481 -> 32 list not yet received). Do NOT mix with the "
                  "paper's Table 2 numbers; every compared model must be re-evaluated on this split.",
        "rule": {
            "base": "32 evenly spaced episodes of the first reversible held-out pool "
                    "(episode >= 55000, 240-600 frames)",
            "replacement": "an excluded base episode is replaced by the next eligible pool episode",
            "irreversible_regex": IRREVERSIBLE.pattern,
            "manual_exclusions": {str(k): v for k, v in MANUAL_EXCLUSIONS.items()},
            "kept_on_purpose": KEEP_NOTE,
        },
        "pool_size": len(pool),
        "replaced": replaced,
        "episodes": [{"episode_index": e, "length": int(eps[e]["length"]), "task": eps[e]["tasks"][0]} for e in chosen],
    }
    Path(args.out).write_text(json.dumps(out, indent=1))
    for r in replaced:
        print(f"{r['removed']} -> {r['replacement']}: {r['replacement_task'][:90]}")


if __name__ == "__main__":
    main()
