#!/usr/bin/env python3
"""Score predicted masks (<stem>_pred.png) against the expert masks with the challenge's pixel metrics.

Per image: IoU, precision, recall, F1 from exact pixel counts (any value > 0 is foreground).
Summary: macro average (mean of the per-image values) and micro average (all pixels pooled).
Conventions follow starter_kit/batch_inference.py: both masks empty -> all metrics 1.

  .venv/bin/python -I scripts/score_predictions.py --pred runs/baseline_bce_dice/pred \
      --masks data/train/Expert-Mask-Images --list splits/val.txt --out runs/baseline_bce_dice/val_metrics
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image


def from_counts(tp, fp, fn):
    if tp + fp + fn == 0:
        return {"iou": 1.0, "precision": 1.0, "recall": 1.0, "f1": 1.0}
    return {"iou": tp / (tp + fp + fn),
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True, help="folder with <stem>_pred.png")
    ap.add_argument("--masks", required=True, help="folder with <stem>.png expert masks")
    ap.add_argument("--list", required=True, help="text file, one image stem per line")
    ap.add_argument("--out", required=True, help="output prefix; writes <out>.json and <out>.csv")
    a = ap.parse_args()

    stems = [s for s in Path(a.list).read_text().split() if s]
    rows, total = [], {"tp": 0, "fp": 0, "fn": 0}
    for stem in stems:
        pred = np.asarray(Image.open(Path(a.pred) / (stem + "_pred.png")).convert("L")) > 0
        truth = np.asarray(Image.open(Path(a.masks) / (stem + ".png")).convert("L")) > 0
        if pred.shape != truth.shape:
            raise ValueError("size mismatch for {}: {} vs {}".format(stem, pred.shape, truth.shape))
        c = {"tp": int((pred & truth).sum()), "fp": int((pred & ~truth).sum()), "fn": int((~pred & truth).sum())}
        for k in total:
            total[k] += c[k]
        row = {"stem": stem, **c, **from_counts(**c),
               "pred_fg": float(pred.mean()), "truth_fg": float(truth.mean())}
        rows.append(row)
        print("{:24s} IoU {:.4f} P {:.4f} R {:.4f} F1 {:.4f} | pred fg {:.2%} truth fg {:.2%}".format(
            stem, row["iou"], row["precision"], row["recall"], row["f1"], row["pred_fg"], row["truth_fg"]))

    summary = {"n_images": len(rows),
               "macro": {m: float(np.mean([r[m] for r in rows])) for m in ("iou", "precision", "recall", "f1")},
               "micro": from_counts(**total), "counts": total,
               "pred_fg": float(np.mean([r["pred_fg"] for r in rows])),
               "truth_fg": float(np.mean([r["truth_fg"] for r in rows]))}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    with out.with_suffix(".csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for name in ("macro", "micro"):
        s = summary[name]
        print("{} over {} images: IoU {:.4f} P {:.4f} R {:.4f} F1 {:.4f}".format(
            name, len(rows), s["iou"], s["precision"], s["recall"], s["f1"]))


if __name__ == "__main__":
    main()
