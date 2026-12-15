#!/usr/bin/env python3
"""Does averaging the out-of-fold probability maps of several cross-validation runs raise the challenge IoU?

Every run directory (runs/cv/NAME) must hold oof/<stem>_prob.png (probability x 255) written by run_cv.sh for
the same folds, so that no frame is scored by a network that trained on it. Each single run and each
combination (names joined with "+") is scored at several thresholds; combinations are also compared frame by
frame with the first run listed.

  .venv/bin/python -I scripts/experiments/ensemble_study.py --runs res_lr1e3 cnx_s dino_b \
      --combos res_lr1e3+cnx_s res_lr1e3+cnx_s+dino_b --out reports/ensemble_study.json
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent


def score(total, n, truths, t):
    """total: list of uint16 sums of n probability maps (each x255). Returns per-image IoU and pooled IoU."""
    per, tp_s, fp_s, fn_s = [], 0, 0, 0
    cut = t * 255.0 * n
    for s, y in zip(total, truths):
        pred = s >= cut
        tp, fp, fn = int((pred & y).sum()), int((pred & ~y).sum()), int((~pred & y).sum())
        per.append(tp / (tp + fp + fn) if tp + fp + fn else 1.0)
        tp_s, fp_s, fn_s = tp_s + tp, fp_s + fp, fn_s + fn
    return np.array(per), tp_s / max(1, tp_s + fp_s + fn_s)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="names under runs/cv, or combinations such as a+b; "
                    "the first is the reference of the paired comparisons")
    ap.add_argument("--compare-at", type=float, default=0.3, help="threshold of the paired comparisons")
    ap.add_argument("--combos", nargs="*", default=[], help="combinations such as a+b+c")
    ap.add_argument("--masks", default=str(ROOT / "data/train/Expert-Mask-Images"))
    ap.add_argument("--list", default=str(ROOT / "splits/cv5/all.txt"))
    ap.add_argument("--thresholds", nargs="+", type=float, default=[0.2, 0.25, 0.3, 0.35, 0.4, 0.5])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    stems = [s for s in Path(a.list).read_text().split() if s]
    truths = [np.asarray(Image.open(Path(a.masks) / (s + ".png")).convert("L")) > 0 for s in stems]
    needed = list(dict.fromkeys(m for c in list(a.runs) + list(a.combos) for m in c.split("+")))
    probs = {r: [np.asarray(Image.open(ROOT / "runs/cv" / r / "oof" / (s + "_prob.png"))).astype(np.uint16)
                 for s in stems] for r in needed}

    res, ref = {}, None
    for name in list(a.runs) + list(a.combos):
        members = name.split("+")
        total = [sum(probs[m][i] for m in members) for i in range(len(stems))]
        rows = {t: score(total, len(members), truths, t) for t in a.thresholds}
        best = max(rows, key=lambda t: rows[t][0].mean())
        entry = {"macro": {str(t): float(rows[t][0].mean()) for t in a.thresholds},
                 "micro": {str(t): float(rows[t][1]) for t in a.thresholds}, "best_threshold": best}
        if ref is None:
            ref = rows
        else:  # paired comparison with the reference run at the same threshold (0.3 if present, else best)
            t = a.compare_at if a.compare_at in rows else best
            d = rows[t][0] - ref[t][0]
            entry["vs_reference"] = {"threshold": t, "mean_diff": float(d.mean()),
                                     "t": float(d.mean() / (d.std(ddof=1) / math.sqrt(len(d)) + 1e-12)),
                                     "better": int((d > 0).sum()), "worse": int((d < 0).sum())}
        res[name] = entry
        line = " ".join("{}:{:.4f}".format(t, rows[t][0].mean()) for t in a.thresholds)
        extra = ""
        if "vs_reference" in entry:
            v = entry["vs_reference"]
            extra = " | vs ref @{} {:+.4f} (t {:.2f}, +{} / -{})".format(
                v["threshold"], v["mean_diff"], v["t"], v["better"], v["worse"])
        print("{:44s} macro {} | micro@{} {:.4f}{}".format(name, line, best, rows[best][1], extra), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"frames": len(stems), "results": res}, indent=2))


if __name__ == "__main__":
    main()
