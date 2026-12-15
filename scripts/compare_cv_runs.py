#!/usr/bin/env python3
"""Compare cross-validation runs frame by frame from their saved out-of-fold probabilities.

Every run is scored at each threshold (macro IoU over the frames against the original expert masks). The runs
after --runs are then compared with the reference at --threshold: mean difference, paired t, frames better and
worse, and a 95 % interval from resampling whole flight segments. With several --ref runs the reference is the
mean of their per-frame scores, and their spread shows how much two runs of one recipe differ.

  .venv/bin/python -I scripts/compare_cv_runs.py --ref slim256_s0 slim256_s1 slim256_s2 \
      --runs aug_none_s0 aug_noise_s0 --out reports/augmentation_test.json
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
THRESHOLDS = [0.15, 0.2, 0.25, 0.3, 0.4, 0.5]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", nargs="+", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--masks", default=str(ROOT / "data/train/Expert-Mask-Images"))
    ap.add_argument("--list", default=str(ROOT / "splits/cv5/all.txt"))
    ap.add_argument("--threshold", type=float, default=0.25)
    ap.add_argument("--out")
    a = ap.parse_args()

    stems = [s for s in Path(a.list).read_text().split() if s]
    n = len(stems)
    members = defaultdict(list)
    for i, s in enumerate(stems):
        members[s.rsplit("_", 1)[0]].append(i)
    seg_ids = list(members)
    truth = [np.asarray(Image.open(Path(a.masks) / (s + ".png")).convert("L")) > 0 for s in stems]

    def score(run):
        out = np.zeros((n, len(THRESHOLDS)))
        for i, s in enumerate(stems):
            p = np.asarray(Image.open(ROOT / "runs/cv" / run / "oof" / (s + "_prob.png")))
            nt = int(truth[i].sum())
            for ti, t in enumerate(THRESHOLDS):
                pred = p >= math.ceil(t * 255 - 1e-9)                  # the same as p / 255 >= t
                tp = int((pred & truth[i]).sum())
                d = int(pred.sum()) + nt - tp
                out[i, ti] = tp / d if d else 1.0
        return out

    per = {r: score(r) for r in dict.fromkeys(a.ref + a.runs)}
    ti = THRESHOLDS.index(a.threshold)
    print("{:22s}".format("macro IoU at") + "".join("{:>8.2f}".format(t) for t in THRESHOLDS))
    for r, v in per.items():
        print("{:22s}".format(r) + "".join("{:8.4f}".format(x) for x in v.mean(axis=0)))

    ref = np.mean([per[r][:, ti] for r in a.ref], axis=0)
    rng = np.random.default_rng(0)
    res = {"threshold": a.threshold, "reference": a.ref, "reference_macro_iou": float(ref.mean()),
           "macro_iou": {r: dict(zip(map(str, THRESHOLDS), v.mean(axis=0).tolist())) for r, v in per.items()},
           "against_reference": {}}
    print("\nagainst the reference {} (macro IoU {:.4f}) at threshold {}:".format(a.ref, ref.mean(), a.threshold))
    for r in dict.fromkeys(a.ref + a.runs):
        d = per[r][:, ti] - ref
        t = d.mean() / (d.std(ddof=1) / np.sqrt(n)) if d.std() > 0 else 0.0
        boots = [d[np.concatenate([members[seg_ids[k]] for k in rng.integers(0, len(seg_ids), len(seg_ids))])].mean()
                 for _ in range(2000)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        res["against_reference"][r] = {"mean": float(d.mean()), "t": float(t), "better": int((d > 0).sum()),
                                       "worse": int((d < 0).sum()), "ci95_by_segment": [float(lo), float(hi)]}
        print("  {:20s} {:+.4f} | t {:+5.1f} | better on {:2d}, worse on {:2d} | 95 % interval {:+.4f} to {:+.4f}".format(
            r, d.mean(), t, int((d > 0).sum()), int((d < 0).sum()), lo, hi))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
        print("written", a.out)


if __name__ == "__main__":
    main()
