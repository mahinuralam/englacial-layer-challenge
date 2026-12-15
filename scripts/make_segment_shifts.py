#!/usr/bin/env python3
"""Row shift per flight segment for inference with networks trained on aligned labels, and how far to trust it.

Networks trained with `train_seg.py --label-shifts` draw every layer in one row convention. The expert masks of
some flight segments sit a few rows above or below it, so a prediction for a frame of such a segment has to be
moved back by whole rows. This script measures, on the out-of-fold predictions of the given runs,
  no shift            the prediction as it is
  training table      the shift that was used to align the labels (--trained-with; uses the frame's own labels)
  all siblings        shift chosen from the other training frames of the segment (leave one frame out)
  one sibling         shift chosen from a single other frame of the segment (what a segment with one training
                      frame offers a test frame), averaged over the possible siblings
and writes the table for the submission: one shift per segment, chosen from all its training frames, kept only
if the segment has at least --min-frames frames and the shift gains at least --min-gain IoU.

  .venv/bin/python -I scripts/make_segment_shifts.py --runs res_canon_seg res_canon_seg_s1 cnx_canon_seg \
      dino_canon_seg --trained-with splits/label_shifts_segment.json --out splits/segment_shifts_canon_ens4.json
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SHIFTS = list(range(-4, 5))
ZERO = SHIFTS.index(0)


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
    ap.add_argument("--trained-with", required=True, help="JSON of make_label_shifts.py that aligned the training labels")
    ap.add_argument("--masks", default=str(ROOT / "data/train/Expert-Mask-Images"))
    ap.add_argument("--list", default=str(ROOT / "splits/cv5/all.txt"))
    ap.add_argument("--threshold", type=float, default=0.25)
    ap.add_argument("--min-gain", type=float, default=0.003)
    ap.add_argument("--min-frames", type=int, default=1, help="segments with fewer training frames get no shift")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    stems = [s for s in Path(a.list).read_text().split() if s]
    n = len(stems)
    grid = np.zeros((n, len(SHIFTS)))
    for i, s in enumerate(stems):
        prob = sum(np.asarray(Image.open(ROOT / "runs/cv" / r / "oof" / (s + "_prob.png"))).astype(np.float32)
                   for r in a.runs) / (255.0 * len(a.runs))
        truth = np.asarray(Image.open(Path(a.masks) / (s + ".png")).convert("L")) > 0
        grid[i] = [iou_moved(prob >= a.threshold, truth, k) for k in SHIFTS]

    def best(rows):
        """Index of the shift with the best mean IoU over the given frames, or of 0 if the gain is too small."""
        mean = grid[rows].mean(axis=0)
        k = int(np.argmax(mean))
        return k if mean[k] - mean[ZERO] >= a.min_gain else ZERO

    seg = [s.rsplit("_", 1)[0] for s in stems]
    members = defaultdict(list)
    for i, g in enumerate(seg):
        members[g].append(i)
    multi = np.array([len(members[g]) > 1 for g in seg])
    trained = json.loads(Path(a.trained_with).read_text())["prediction_shift"]

    none = grid[:, ZERO]
    table = np.array([grid[i, SHIFTS.index(int(trained[s]))] for i, s in enumerate(stems)])
    siblings = np.array([grid[i, best([j for j in members[seg[i]] if j != i])] if multi[i] else grid[i, ZERO]
                         for i in range(n)])
    one = np.array([np.mean([grid[i, best([j])] for j in members[seg[i]] if j != i]) if multi[i] else grid[i, ZERO]
                    for i in range(n)])

    def line(name, v):
        print("{:44s} macro IoU {:.4f} | {} frames with a sibling {:.4f} | {} without {:.4f}".format(
            name, v.mean(), int(multi.sum()), v[multi].mean(), int((~multi).sum()), v[~multi].mean()))

    line("no shift (threshold {})".format(a.threshold), none)
    line("training table (uses the frame's own labels)", table)
    line("shift from all sibling frames", siblings)
    line("shift from one sibling frame", one)
    d = one[multi] - none[multi]
    print("one sibling vs no shift on the {} frames: {:+.4f} (t {:.2f})".format(
        int(multi.sum()), d.mean(), d.mean() / (d.std(ddof=1) / np.sqrt(len(d)) + 1e-12)))

    big = np.array([abs(SHIFTS[best(members[g])]) >= 3 for g in seg])
    for name, sel in (("segments shifted by 3 rows or more", multi & big), ("all other segments", multi & ~big)):
        print("{:36s} {:2d} frames with a sibling | no shift {:.4f} | all siblings {:.4f} | one sibling {:.4f}".format(
            name, int(sel.sum()), none[sel].mean(), siblings[sel].mean(), one[sel].mean()))

    out, rows = {}, []
    for g, idx in sorted(members.items()):
        k = best(idx) if len(idx) >= a.min_frames else ZERO
        t = int(trained[stems[idx[0]]])
        if SHIFTS[best(idx)] or t:
            loo = "" if len(idx) < 2 else " | left out one frame at a time: all siblings {:.4f}, one sibling {:.4f}".format(
                siblings[idx].mean(), one[idx].mean())
            rows.append("  {:18s} {} frame(s) | shift {:+d} (best {:+d}) | aligned in training with {:+d} | IoU {:.4f} -> "
                        "{:.4f}{}".format(g, len(idx), SHIFTS[k], SHIFTS[best(idx)], t, grid[idx, ZERO].mean(),
                                          grid[idx, best(idx)].mean(), loo))
        if SHIFTS[k]:
            out[g.replace("Data_", "")] = SHIFTS[k]
    print("segments with a shift in either table:")
    print("\n".join(rows))
    final = np.array([grid[i, SHIFTS.index(out.get(seg[i].replace("Data_", ""), 0))] for i in range(n)])
    line("table written (uses the frame's own labels)", final)
    Path(a.out).write_text(json.dumps({"runs": a.runs, "threshold": a.threshold, "min_gain": a.min_gain,
                                       "min_frames": a.min_frames, "segment_shift": out}, indent=1))
    print("wrote {} ({} segments with a shift)".format(a.out, len(out)))


if __name__ == "__main__":
    main()
