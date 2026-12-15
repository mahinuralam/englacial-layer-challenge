#!/usr/bin/env python3
"""Would snapping the network's lines onto the dark troughs of the radargram raise the exact-pixel IoU?

Most predicted pixels that miss a label miss it by one row. The expert lines follow the dark troughs (strong
echo), at a row offset that differs between flight segments. This study
  1. measures how exactly troughs reproduce the labels once the offset of the frame is known
     ("perfect selection": troughs kept only where a label is within 1 row), and
  2. replaces the network output by trough pixels that the network supports (probability >= t within 2 rows),
     drawn as 2-row lines at an offset that is global, taken from sibling frames of the same flight segment
     (leave one frame out), or chosen per frame with its own label (oracle, upper bound only).

  .venv/bin/python -I scripts/experiments/snap_study.py --runs res_lr1e3 res_s1 cnx_s dino_b --out reports/snap_study.json
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter1d, uniform_filter1d

ROOT = Path(__file__).resolve().parent.parent.parent
OFFSETS = list(range(-3, 4))
THRESHOLDS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40]
MARGIN = 20  # rows skipped next to the white padding (the surface is never labelled)


def trough_score(grey, along):
    """Dip (grey levels) at every column-wise local minimum of the detrended, along-track smoothed image."""
    g = uniform_filter1d(grey.astype(np.float32), size=along, axis=1, mode="nearest")
    hp = g - uniform_filter1d(g, size=15, axis=0, mode="nearest")
    is_min = np.zeros(hp.shape, bool)
    is_min[1:-1] = (hp[1:-1] <= hp[:-2]) & (hp[1:-1] < hp[2:])
    white = grey >= 255
    top = np.cumprod(white, axis=0).sum(axis=0)
    bottom = np.cumprod(white[::-1], axis=0).sum(axis=0)
    rows = np.arange(grey.shape[0])[:, None]
    valid = (rows >= top[None, :] + MARGIN) & (rows < grey.shape[0] - bottom[None, :] - MARGIN)
    return np.where(is_min & valid, -hp, 0.0)


def draw(points, offset):
    """2-row line for every trough pixel at row r: rows r-1+offset and r+offset."""
    out = np.zeros_like(points)
    h = points.shape[0]
    for d in (offset - 1, offset):
        if d == 0:
            out |= points
        elif d > 0:
            out[d:] |= points[:h - d]
        else:
            out[:d] |= points[-d:]
    return out


def near(mask, k):
    return maximum_filter1d(mask.astype(np.uint8), size=2 * k + 1, axis=0, mode="constant") > 0


def iou(pred, truth):
    tp = int((pred & truth).sum())
    d = int(pred.sum()) + int(truth.sum()) - tp
    return tp / d if d else 1.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--images", default=str(ROOT / "data/train/Raw-Images"))
    ap.add_argument("--masks", default=str(ROOT / "data/train/Expert-Mask-Images"))
    ap.add_argument("--list", default=str(ROOT / "splits/cv5/all.txt"))
    ap.add_argument("--along", type=int, nargs="+", default=[5, 9, 21])
    ap.add_argument("--dips", type=float, nargs="+", default=[0.5, 1.0, 2.0])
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

    greys = [np.asarray(Image.open(Path(a.images) / (s + ".png")).convert("L")) for s in stems]
    truths = [np.asarray(Image.open(Path(a.masks) / (s + ".png")).convert("L")) > 0 for s in stems]
    probs = [sum(np.asarray(Image.open(ROOT / "runs/cv" / r / "oof" / (s + "_prob.png"))).astype(np.float32)
                 for r in a.runs) / (255.0 * len(a.runs)) for s in stems]
    support = [maximum_filter1d(p, size=5, axis=0, mode="constant") for p in probs]
    base = np.array([iou(p >= a.base_threshold, y) for p, y in zip(probs, truths)])
    res = {"runs": a.runs, "frames": n, "network_only": float(base.mean()), "settings": {}}
    print("network only, threshold {}: macro IoU {:.4f} | {} frames with a sibling {:.4f}".format(
        a.base_threshold, base.mean(), int(has_sib.sum()), base[has_sib].mean()), flush=True)

    def pick(i, table):
        others = sibs[i] if sibs[i] else [j for j in range(n) if j != i]
        mean = table[others].mean(axis=0)
        return np.unravel_index(int(np.argmax(mean)), mean.shape)

    best = None
    for along in a.along:
        scores = [trough_score(g, along) for g in greys]
        for dip in a.dips:
            troughs = [s >= dip for s in scores]
            # 1. how exactly do troughs reproduce the labels when selection is perfect?
            ceil = np.zeros((n, len(OFFSETS)))
            for i in range(n):
                for oi, o in enumerate(OFFSETS):
                    drawn = draw(troughs[i], o)
                    ceil[i, oi] = iou(drawn & near(truths[i], 1), truths[i])
            g_o = int(np.argmax(ceil.mean(axis=0)))
            # 2. troughs supported by the network
            grid = np.zeros((n, len(OFFSETS), len(THRESHOLDS)))
            for i in range(n):
                for ti, t in enumerate(THRESHOLDS):
                    kept = troughs[i] & (support[i] >= t)
                    for oi, o in enumerate(OFFSETS):
                        grid[i, oi, ti] = iou(draw(kept, o), truths[i])
            flat = grid.mean(axis=0)
            go, gt = np.unravel_index(int(np.argmax(flat)), flat.shape)
            sib_o = np.array([grid[i, pick(i, grid[:, :, gt])[0], gt] for i in range(n)])
            sib_ot = np.array([grid[(i,) + tuple(pick(i, grid))] for i in range(n)])
            orc_o = grid[:, :, gt].max(axis=1)
            row = {"perfect_selection_global_offset": float(ceil[:, g_o].mean()),
                   "perfect_selection_oracle_offset": float(ceil.max(axis=1).mean()),
                   "snap_global": float(flat[go, gt]), "global_offset": OFFSETS[go], "global_threshold": THRESHOLDS[gt],
                   "snap_sibling_offset": float(sib_o.mean()), "snap_sibling_offset_threshold": float(sib_ot.mean()),
                   "snap_oracle_offset": float(orc_o.mean()),
                   "snap_sibling_offset_with_sibling": float(sib_o[has_sib].mean())}
            res["settings"]["along{}_dip{}".format(along, dip)] = row
            print("smoothing {:2d} dip {:3.1f} | perfect selection: global offset {:+d} -> {:.4f}, oracle offset {:.4f} | "
                  "snapped: global ({:+d}, t {:.2f}) {:.4f}, sibling offset {:.4f}, sibling offset+t {:.4f}, "
                  "oracle offset {:.4f}".format(along, dip, OFFSETS[g_o], row["perfect_selection_global_offset"],
                                                row["perfect_selection_oracle_offset"], OFFSETS[go], THRESHOLDS[gt],
                                                row["snap_global"], row["snap_sibling_offset"],
                                                row["snap_sibling_offset_threshold"], row["snap_oracle_offset"]),
                  flush=True)
            if best is None or row["snap_sibling_offset"] > best[0]:
                best = (row["snap_sibling_offset"], along, dip, sib_o, grid, gt)

    score, along, dip, sib_o, grid, gt = best
    d = sib_o - base
    hist = defaultdict(int)
    for i in range(n):
        hist[OFFSETS[int(np.argmax(grid[i, :, gt]))]] += 1
    res["best"] = {"along": along, "dip": dip, "macro_iou": float(score), "vs_network": float(d.mean()),
                   "better": int((d > 0).sum()), "worse": int((d < 0).sum()),
                   "best_offset_histogram": dict(sorted(hist.items()))}
    print("best snapped setting with sibling offsets: smoothing {} dip {} -> {:.4f} ({:+.4f} vs network only; "
          "better on {} frames, worse on {}) | per-frame best offsets {}".format(
              along, dip, score, d.mean(), int((d > 0).sum()), int((d < 0).sum()), dict(sorted(hist.items()))))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
