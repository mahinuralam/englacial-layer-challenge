#!/usr/bin/env python3
"""A reference without learning: mark every dark trough of the radargram as a 2-pixel line.

Englacial layers are dark lines (strong echo = dark). The detector smooths along the track, removes the
vertical trend, and takes every column-wise local minimum whose dip is at least T grey levels. A trough at
row r is drawn on rows r-1 and r, the typical position of the expert labels (data scout, section 3).
The first and last rows next to the white padding are skipped because the surface is never labelled.

Reported for a sweep of T: exact IoU / precision / recall, the same with a 1-row tolerance, and the
precision inside the labelled band only (between the first and the last label of each column). The last
number says how many of the troughs an annotator could have labelled were in fact labelled.

  .venv/bin/python -I scripts/experiments/trough_reference.py --images data/train/Raw-Images \
      --masks data/train/Expert-Mask-Images --list splits/val.txt --out reports/trough_reference_val.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter1d, uniform_filter1d

DIPS = [0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 14]


def trough_score(grey, along, margin):
    g = uniform_filter1d(grey.astype(np.float32), size=along, axis=1, mode="nearest")
    hp = g - uniform_filter1d(g, size=15, axis=0, mode="nearest")
    is_min = np.zeros(hp.shape, bool)
    is_min[1:-1] = (hp[1:-1] <= hp[:-2]) & (hp[1:-1] < hp[2:])
    white = grey >= 255
    top = np.cumprod(white, axis=0).sum(axis=0)              # white rows above the data, per column
    bottom = np.cumprod(white[::-1], axis=0).sum(axis=0)     # white rows below the data, per column
    rows = np.arange(grey.shape[0])[:, None]
    valid = (rows >= top[None, :] + margin) & (rows < grey.shape[0] - bottom[None, :] - margin)
    return np.where(is_min & valid, -hp, 0.0)


def draw(score, dip):
    t = score >= dip
    out = t.copy()
    out[:-1] |= t[1:]          # row r-1
    return out


def dilate_rows(mask, k):
    return maximum_filter1d(mask.astype(np.uint8), size=2 * k + 1, axis=0, mode="constant") > 0


def band(truth):
    has = truth.any(axis=0)
    rows = np.arange(truth.shape[0])[:, None]
    first = truth.argmax(axis=0)[None, :]
    last = (truth.shape[0] - 1 - truth[::-1].argmax(axis=0))[None, :]
    return has[None, :] & (rows >= first - 1) & (rows <= last + 1)


def ratio(a, b):
    return a / b if b else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--list", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--along", type=int, nargs="+", default=[5, 9, 21, 41], help="along-track smoothing widths to try")
    ap.add_argument("--margin", type=int, default=20, help="rows skipped next to the white padding")
    a = ap.parse_args()

    stems = [s for s in Path(a.list).read_text().split() if s]
    greys = [np.asarray(Image.open(Path(a.images) / (s + ".png")).convert("L")) for s in stems]
    truths = [np.asarray(Image.open(Path(a.masks) / (s + ".png")).convert("L")) > 0 for s in stems]
    near = [dilate_rows(y, 1) for y in truths]
    bands = [band(y) for y in truths]

    res = {"n_images": len(stems), "margin": a.margin, "results": {}}
    for along in a.along:
        scores = [trough_score(g, along, a.margin) for g in greys]
        print("along-track smoothing {} columns".format(along))
        print("   dip | macro IoU   P     R   | micro IoU   P     R   | +-1 row P    R   | in-band +-1 P | pred fg")
        res["results"][str(along)] = {}
        for dip in DIPS:
            per, tot = [], np.zeros(7)
            for sc, y, yn, b in zip(scores, truths, near, bands):
                p = draw(sc, dip)
                tp, fp, fn = int((p & y).sum()), int((p & ~y).sum()), int((~p & y).sum())
                per.append((ratio(tp, tp + fp + fn), ratio(tp, tp + fp), ratio(tp, tp + fn)))
                tot += (tp, fp, fn, int((p & yn).sum()), int((y & dilate_rows(p, 1)).sum()),
                        int((p & b & yn).sum()), int((p & b).sum()))
            per = np.array(per).mean(axis=0)
            tp, fp, fn, hit_p, hit_r, band_hit, band_all = tot
            row = {"macro_iou": float(per[0]), "macro_p": float(per[1]), "macro_r": float(per[2]),
                   "micro_iou": ratio(tp, tp + fp + fn), "micro_p": ratio(tp, tp + fp), "micro_r": ratio(tp, tp + fn),
                   "p_tol1": ratio(hit_p, tp + fp), "r_tol1": ratio(hit_r, tp + fn),
                   "p_tol1_in_band": ratio(band_hit, band_all),
                   "pred_fg": (tp + fp) / sum(y.size for y in truths)}
            res["results"][str(along)][str(dip)] = row
            print("  {:4.1f} |  {:.4f}  {:.3f} {:.3f} |  {:.4f}  {:.3f} {:.3f} |   {:.3f}  {:.3f} |     {:.3f}     | {:.2%}".format(
                dip, row["macro_iou"], row["macro_p"], row["macro_r"], row["micro_iou"], row["micro_p"],
                row["micro_r"], row["p_tol1"], row["r_tol1"], row["p_tol1_in_band"], row["pred_fg"]))
    Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
