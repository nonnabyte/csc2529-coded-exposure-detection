"""Drop the optimizer state from kept learning-curve snapshots (ckpt_00*.pt) to save
disk; ckpt_last.pt is never touched (resuming needs its optimizer state).

    python scripts/strip_snapshots.py $RUNS/V2_s0 [--min_age 600]
"""
import argparse
import os
import time
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--min_age", type=float, default=600, help="seconds since last write")
    args = ap.parse_args()
    for root in args.roots:
        for path in sorted(Path(root).glob("*/ckpt_00*.pt")):
            if time.time() - path.stat().st_mtime < args.min_age:
                continue
            s = torch.load(path, map_location="cpu", weights_only=False)
            if "opt" not in s:
                continue
            del s["opt"]
            tmp = path.with_suffix(".pt.tmp")
            torch.save(s, tmp)
            os.replace(tmp, path)
            print(f"stripped {path}", flush=True)


if __name__ == "__main__":
    main()
