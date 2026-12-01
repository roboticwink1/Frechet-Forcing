"""Gate: do the released base and FF checkpoints reproduce the paper's order of magnitude?

Paper, DROID, frames 2,997-4,001: CLIP-FD 431 (base) vs 44 (FF), FVD 2,058 vs 81.
The FD-based variants are only trained once our protocol shows the same picture, i.e. both
ratios base/FF exceed ``--min_ratio``. Exit code 0 = pass, 1 = fail.
"""

import argparse
import json
import sys
from pathlib import Path

PAPER = {"clip_fd": (431.0, 44.0), "fvd": (2058.0, 81.0)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="outputs/cvpr27/droid_replay")
    p.add_argument("--bin", default="2998-4001")
    p.add_argument("--min_ratio", type=float, default=3.0)
    args = p.parse_args()
    rows = {t: json.loads((Path(args.root) / t / "metrics.json").read_text())["bins"][args.bin] for t in ("base", "ff")}
    ok = True
    for key, (pb, pf) in PAPER.items():
        b, f = rows["base"][key], rows["ff"][key]
        ratio = b / max(f, 1e-8)
        ok &= ratio >= args.min_ratio
        print(f"{key}: base {b:.1f} vs ff {f:.1f} (x{ratio:.1f}); paper {pb:.0f} vs {pf:.0f} (x{pb / pf:.1f})")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
