#!/usr/bin/env python3
"""Which post-processing of saved probability maps (<stem>_prob.png) raises the challenge IoU?

Tested on out-of-fold probabilities so that nothing is tuned on frames the model trained on:
  threshold    plain thresholds
  length       drop predicted lines (8-connected components) shorter than L columns
  hysteresis   keep pixels above a low threshold only in components that reach a high threshold
  both         hysteresis followed by the length filter

  .venv/bin/python -I scripts/experiments/postprocess_study.py --prob-dir runs/cv/res_lr1e3/oof \
      --masks data/train/Expert-Mask-Images --list splits/cv5/all.txt --out runs/cv/res_lr1e3/postprocess.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

EIGHT = np.ones((3, 3), bool)


def counts(pred, truth):
    return int((pred & truth).sum()), int((pred & ~truth).sum()), int((~pred & truth).sum())


def summarise(per):
    iou = [tp / (tp + fp + fn) if tp + fp + fn else 1.0 for tp, fp, fn in per]
    pre = [tp / (tp + fp) if tp + fp else 0.0 for tp, fp, fn in per]
    rec = [tp / (tp + fn) if tp + fn else 0.0 for tp, fp, fn in per]
    tp, fp, fn = np.sum(per, axis=0)
    return {"macro_iou": float(np.mean(iou)), "macro_p": float(np.mean(pre)), "macro_r": float(np.mean(rec)),
            "micro_iou": float(tp / (tp + fp + fn))}


def keep_long(mask, min_cols):
    if min_cols <= 1:
        return mask
    lab, n = ndimage.label(mask, structure=EIGHT)
    if n == 0:
        return mask
    width = np.array([s[1].stop - s[1].start for s in ndimage.find_objects(lab)])
    return np.concatenate(([False], width >= min_cols))[lab]


def hysteresis(prob, low, high):
    lab, n = ndimage.label(prob >= low, structure=EIGHT)
    if n == 0:
        return lab > 0
    peak = ndimage.maximum(prob, lab, index=np.arange(1, n + 1))
    return np.concatenate(([False], peak >= high))[lab]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prob-dir", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--list", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    stems = [s for s in Path(a.list).read_text().split() if s]
    probs = [np.asarray(Image.open(Path(a.prob_dir) / (s + "_prob.png"))).astype(np.float32) / 255.0 for s in stems]
    truths = [np.asarray(Image.open(Path(a.masks) / (s + ".png")).convert("L")) > 0 for s in stems]
    res = {}

    def run(name, fn):
        s = summarise([counts(fn(p), y) for p, y in zip(probs, truths)])
        res[name] = s
        print("{:34s} macro IoU {:.4f} (P {:.3f} R {:.3f}) | micro IoU {:.4f}".format(
            name, s["macro_iou"], s["macro_p"], s["macro_r"], s["micro_iou"]), flush=True)

    for t in (0.2, 0.3, 0.4, 0.5, 0.6):
        run("threshold {}".format(t), lambda p, t=t: p >= t)
    for t in (0.3, 0.4, 0.5):
        for length in (8, 16, 32, 64, 128):
            run("threshold {} length>={}".format(t, length), lambda p, t=t, n=length: keep_long(p >= t, n))
    for low in (0.2, 0.3, 0.4):
        for high in (0.5, 0.6, 0.7, 0.8):
            run("hysteresis {}/{}".format(low, high), lambda p, lo=low, hi=high: hysteresis(p, lo, hi))
    for low, high in ((0.3, 0.6), (0.3, 0.7), (0.4, 0.7)):
        for length in (32, 64, 128):
            run("hysteresis {}/{} length>={}".format(low, high, length),
                lambda p, lo=low, hi=high, n=length: keep_long(hysteresis(p, lo, hi), n))
    best = max(res, key=lambda k: res[k]["macro_iou"])
    print("best by macro IoU: {} -> {:.4f}".format(best, res[best]["macro_iou"]))
    Path(a.out).write_text(json.dumps({"results": res, "best": best}, indent=2))


if __name__ == "__main__":
    main()
