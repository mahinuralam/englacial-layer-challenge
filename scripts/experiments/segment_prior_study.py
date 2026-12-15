#!/usr/bin/env python3
"""How much would per-flight-segment settings add to out-of-fold predictions?

For every frame the setting (row shift, threshold, labelled depth band) is chosen from the OTHER labelled frames
of the same flight segment (leave one frame out). That is what could be done for a test frame whose segment also
has training frames. Frames without such a sibling use the setting that is best over all other frames.
"oracle" rows choose per frame with the frame's own label; they are upper bounds, not achievable scores.

  .venv/bin/python -I scripts/experiments/segment_prior_study.py --runs res_lr1e3 res_s1 cnx_s dino_b \
      --out reports/segment_prior_study.json
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent
SHIFTS = list(range(-4, 5))
THRESHOLDS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]
MARGIN = 8  # rows added on both sides of a depth band taken from sibling frames


def iou(pred, truth):
    tp = int((pred & truth).sum())
    d = int(pred.sum()) + int(truth.sum()) - tp
    return tp / d if d else 1.0


def moved(pred, s):
    """pred moved down by s rows; rows moved out of the frame are dropped."""
    if s == 0:
        return pred
    out = np.zeros_like(pred)
    if s > 0:
        out[s:] = pred[:-s]
    else:
        out[:s] = pred[-s:]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="runs under runs/cv whose probabilities are averaged")
    ap.add_argument("--images", default=str(ROOT / "data/train/Raw-Images"))
    ap.add_argument("--masks", default=str(ROOT / "data/train/Expert-Mask-Images"))
    ap.add_argument("--list", default=str(ROOT / "splits/cv5/all.txt"))
    ap.add_argument("--base-threshold", type=float, default=0.25)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    stems = [s for s in Path(a.list).read_text().split() if s]
    n = len(stems)
    seg = [s.rsplit("_", 1)[0] for s in stems]
    members = defaultdict(list)
    for i, g in enumerate(seg):
        members[g].append(i)
    sibs = [[j for j in members[seg[i]] if j != i] for i in range(n)]
    has_sib = np.array([bool(x) for x in sibs])

    probs, truths, tops, bands = [], [], [], []
    for s in stems:
        p = sum(np.asarray(Image.open(ROOT / "runs/cv" / r / "oof" / (s + "_prob.png"))).astype(np.float32)
                for r in a.runs) / (255.0 * len(a.runs))
        y = np.asarray(Image.open(Path(a.masks) / (s + ".png")).convert("L")) > 0
        grey = np.asarray(Image.open(Path(a.images) / (s + ".png")).convert("L"))
        data_rows = np.flatnonzero(grey.mean(axis=1) < 254.5)
        top = int(data_rows[0]) if len(data_rows) else 0
        rows = np.flatnonzero(y.any(axis=1))
        probs.append(p), truths.append(y), tops.append(top)
        bands.append((int(rows[0]) - top, int(rows[-1]) - top) if len(rows) else None)

    ti0, si0 = THRESHOLDS.index(a.base_threshold), SHIFTS.index(0)
    grid = np.zeros((n, len(SHIFTS), len(THRESHOLDS)))
    for i in range(n):
        for ti, t in enumerate(THRESHOLDS):
            pred = probs[i] >= t
            for si, s in enumerate(SHIFTS):
                grid[i, si, ti] = iou(moved(pred, s), truths[i])

    def choose(i, table):
        """Index (flattened) of the best setting for frame i judged on its siblings, else on all other frames."""
        others = sibs[i] if sibs[i] else [j for j in range(n) if j != i]
        mean = table[others].mean(axis=0)
        return np.unravel_index(int(np.argmax(mean)), mean.shape)

    def sibling_band(i):
        b = [bands[j] for j in sibs[i] if bands[j] is not None]
        if not b:
            return None
        return min(x[0] for x in b) - MARGIN, max(x[1] for x in b) + MARGIN

    def with_band(pred, i, band):
        if band is None:
            return pred
        out = np.zeros_like(pred)
        lo, hi = max(0, tops[i] + band[0]), min(pred.shape[0], tops[i] + band[1] + 1)
        out[lo:hi] = pred[lo:hi]
        return out

    res = {}

    def report(name, per):
        per = np.asarray(per)
        res[name] = {"macro_iou": float(per.mean()), "with_sibling": float(per[has_sib].mean()),
                     "without_sibling": float(per[~has_sib].mean()) if (~has_sib).any() else None}
        print("{:58s} macro IoU {:.4f} | {} frames with a sibling {:.4f} | {} without {:.4f}".format(
            name, per.mean(), int(has_sib.sum()), per[has_sib].mean(), int((~has_sib).sum()),
            per[~has_sib].mean() if (~has_sib).any() else float("nan")), flush=True)
        return per

    base = report("no correction (threshold {})".format(a.base_threshold), grid[:, si0, ti0])

    # row shift only
    pick = [choose(i, grid[:, :, ti0])[0] for i in range(n)]
    shift_loo = report("row shift from sibling frames", [grid[i, pick[i], ti0] for i in range(n)])
    report("row shift, oracle per frame", grid[:, :, ti0].max(axis=1))
    hist = defaultdict(int)
    for i in range(n):
        hist[SHIFTS[int(np.argmax(grid[i, :, ti0]))]] += 1
    res["best_shift_histogram"] = dict(sorted(hist.items()))
    seg_spread = [np.std([SHIFTS[int(np.argmax(grid[j, :, ti0]))] for j in m]) for m in members.values() if len(m) > 1]
    res["best_shift_sd_within_segment"] = float(np.mean(seg_spread))
    res["best_shift_sd_overall"] = float(np.std([SHIFTS[int(np.argmax(grid[i, :, ti0]))] for i in range(n)]))

    # threshold only
    pick_t = [choose(i, grid[:, si0, :])[0] for i in range(n)]
    report("threshold from sibling frames", [grid[i, si0, pick_t[i]] for i in range(n)])
    report("threshold, oracle per frame", grid[:, si0, :].max(axis=1))

    # shift and threshold together
    pick_st = [choose(i, grid) for i in range(n)]
    report("row shift + threshold from sibling frames", [grid[i, s, t] for i, (s, t) in enumerate(pick_st)])
    report("row shift + threshold, oracle per frame", grid.reshape(n, -1).max(axis=1))

    # depth band
    report("depth band from sibling frames",
           [iou(with_band(probs[i] >= a.base_threshold, i, sibling_band(i)), truths[i]) for i in range(n)])
    report("depth band, oracle per frame",
           [iou(with_band(probs[i] >= a.base_threshold, i, bands[i]), truths[i]) for i in range(n)])

    # everything taken from sibling frames
    allp = []
    for i, (s, t) in enumerate(pick_st):
        pred = moved(probs[i] >= THRESHOLDS[t], SHIFTS[s])
        allp.append(iou(with_band(pred, i, sibling_band(i)), truths[i]))
    allp = report("row shift + threshold + depth band from sibling frames", allp)
    shb = report("row shift + depth band from sibling frames",
                 [iou(with_band(moved(probs[i] >= a.base_threshold, SHIFTS[pick[i]]), i, sibling_band(i)), truths[i])
                  for i in range(n)])

    for name, per in (("row shift", shift_loo), ("row shift + depth band", shb), ("all three", allp)):
        d = per - base
        print("{:24s} vs no correction: {:+.4f} | better on {} frames, worse on {}".format(
            name, d.mean(), int((d > 0).sum()), int((d < 0).sum())))
    print("best-shift histogram", res["best_shift_histogram"], "| sd within segment {:.2f}, overall {:.2f}".format(
        res["best_shift_sd_within_segment"], res["best_shift_sd_overall"]))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"runs": a.runs, "frames": n, "results": res}, indent=2))


if __name__ == "__main__":
    main()
