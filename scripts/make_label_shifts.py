#!/usr/bin/env python3
"""Estimate the row convention of the expert masks per flight segment (or per frame).

The expert lines of some flight segments sit a few rows above or below where the networks draw them, and the
offset is nearly constant within a segment. For every frame this script finds the whole-row shift of the
out-of-fold prediction that fits the expert mask best, then writes
  prediction_shift  rows to move a prediction down so that it matches the frame's own masks
  label_shift       the opposite: rows to move the mask down so that all frames share one convention
With --mode segment (default) one shift is chosen per flight segment (best mean IoU over its frames); with
--mode frame every frame gets its own. A shift is kept only if it gains at least --min-gain IoU over no shift.

  .venv/bin/python -I scripts/make_label_shifts.py --runs res_lr1e3 res_s1 cnx_s dino_b \
      --mode segment --out splits/label_shifts_segment.json
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SHIFTS = list(range(-4, 5))


def iou_moved(pred, truth, s):
    """IoU of pred moved down by s rows."""
    h = pred.shape[0]
    if s > 0:
        p, y, lost = pred[:h - s], truth[s:], int(truth[:s].sum())
    elif s < 0:
        p, y, lost = pred[-s:], truth[:h + s], int(truth[h + s:].sum())
    else:
        p, y, lost = pred, truth, 0
    tp = int((p & y).sum())
    d = int(p.sum()) + int(y.sum()) - tp + lost
    return tp / d if d else 1.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="runs under runs/cv whose out-of-fold probabilities are averaged")
    ap.add_argument("--masks", default=str(ROOT / "data/train/Expert-Mask-Images"))
    ap.add_argument("--list", default=str(ROOT / "splits/cv5/all.txt"))
    ap.add_argument("--threshold", type=float, default=0.25)
    ap.add_argument("--mode", choices=("segment", "frame"), default="segment")
    ap.add_argument("--min-gain", type=float, default=0.003)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    stems = [s for s in Path(a.list).read_text().split() if s]
    grid = np.zeros((len(stems), len(SHIFTS)))
    for i, s in enumerate(stems):
        prob = sum(np.asarray(Image.open(ROOT / "runs/cv" / r / "oof" / (s + "_prob.png"))).astype(np.float32)
                   for r in a.runs) / (255.0 * len(a.runs))
        truth = np.asarray(Image.open(Path(a.masks) / (s + ".png")).convert("L")) > 0
        pred = prob >= a.threshold
        grid[i] = [iou_moved(pred, truth, k) for k in SHIFTS]

    zero = SHIFTS.index(0)

    def best(rows):
        mean = grid[rows].mean(axis=0)
        k = int(np.argmax(mean))
        return SHIFTS[k] if mean[k] - mean[zero] >= a.min_gain else 0

    groups = defaultdict(list)
    for i, s in enumerate(stems):
        groups[s.rsplit("_", 1)[0] if a.mode == "segment" else s].append(i)
    shift = {}
    for rows in groups.values():
        k = best(rows)
        for i in rows:
            shift[stems[i]] = k
    before = grid[:, zero].mean()
    after = np.mean([grid[i, SHIFTS.index(shift[s])] for i, s in enumerate(stems)])
    print("mode {} | frames {} | shifts used {} | macro IoU of the predictions {:.4f} -> {:.4f} with the shifts".format(
        a.mode, len(stems), dict(sorted(Counter(shift.values()).items())), before, after))
    Path(a.out).write_text(json.dumps({
        "mode": a.mode, "runs": a.runs, "threshold": a.threshold, "min_gain": a.min_gain,
        "prediction_shift": shift, "label_shift": {s: -k for s, k in shift.items()}}, indent=1))


if __name__ == "__main__":
    main()
