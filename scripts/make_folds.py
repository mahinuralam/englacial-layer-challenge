#!/usr/bin/env python3
"""Grouped 5-fold cross-validation lists. Whole flight segments stay together.

Fold 0 is the existing 80/20 split (splits/val.txt). The other 56 frames are spread over folds 1-4,
14 frames each, by a random search that balances label density between the folds.

  .venv/bin/python -I scripts/make_folds.py --stats reports/per_image_stats.csv --val splits/val.txt --out splits/cv5
"""
import argparse
import csv
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stats", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.stats)))
    fg = {r["stem"]: float(r["fg_fraction"]) for r in rows}
    seg = {r["stem"]: r["segment"] for r in rows}
    val0 = [s for s in Path(a.val).read_text().split() if s]
    rest = sorted(s for s in fg if s not in set(val0))
    segments = sorted({seg[s] for s in rest})
    if {seg[s] for s in val0} & set(segments):
        raise ValueError("a segment of fold 0 also occurs outside it")
    members = {g: [s for s in rest if seg[s] == g] for g in segments}
    sizes = np.array([len(members[g]) for g in segments])
    target = len(rest) // 4

    rng = np.random.default_rng(a.seed)
    best, best_score = None, np.inf
    for _ in range(200000):
        order = rng.permutation(len(segments))
        fold = np.full(len(segments), -1)
        count = np.zeros(4, int)
        for i in order:                                   # random first fit
            options = [k for k in rng.permutation(4) if count[k] + sizes[i] <= target]
            if not options:
                break
            fold[i] = options[0]
            count[options[0]] += sizes[i]
        if (fold < 0).any():
            continue
        means = [np.mean([np.log10(fg[s]) for i, g in enumerate(segments) if fold[i] == k for s in members[g]]) for k in range(4)]
        score = np.std(means)
        if score < best_score:
            best, best_score = fold.copy(), score
    if best is None:
        raise RuntimeError("no assignment with equal fold sizes found")

    folds = [val0] + [sorted(s for i, g in enumerate(segments) if best[i] == k for s in members[g]) for k in range(4)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    everything = sorted(fg)
    for k, val in enumerate(folds):
        train = [s for s in everything if s not in set(val)]
        (out / "fold{}_val.txt".format(k)).write_text("\n".join(val) + "\n")
        (out / "fold{}_train.txt".format(k)).write_text("\n".join(train) + "\n")
        print("fold {}: {} val frames, {} segments, median label share {:.2%}, mean {:.2%}".format(
            k, len(val), len({seg[s] for s in val}), np.median([fg[s] for s in val]), np.mean([fg[s] for s in val])))
    (out / "all.txt").write_text("\n".join(everything) + "\n")


if __name__ == "__main__":
    main()
