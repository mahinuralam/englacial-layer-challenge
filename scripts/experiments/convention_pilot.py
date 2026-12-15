#!/usr/bin/env python3
"""Pilot: a fusion head for the ensemble that adapts to the labelling convention of a flight segment.

The members' out-of-fold probabilities (runs/cv/<run>/oof/<frame>_prob.png) are turned into logits z_m. A head

    out(r, c) = sum_m sum_d w[m, d] * z_m(r + d, c) + b,      d = -K .. K

gives the logit of "layer". Its M * (2K + 1) + 1 numbers can express member weights, a row shift (also a fraction
of a row), thicker or thinner lines and a threshold.

  global head    fitted on the frames of the other four folds (stacking; it knows nothing about the query's flight)
  context head   starts from the global head of the query's fold and is fitted on the labelled sibling frames of
                 the query's flight segment (the query itself is left out), pulled back to the global head by
                 lam / k * (|w - w_global|^2 + 0.1 * (b - b_global)^2) for k sibling frames
  oracle head    the same fit on the query's own label with lam = 0: an upper bound, not an achievable score

The folds are grouped by flight segment, so the query and its siblings were predicted by networks that saw no frame
of that segment. Frames without a sibling keep the global head. Every score is against the original expert mask.
Reference rows: the plain average of the probabilities at a fixed threshold, and a whole-row shift of that mask
chosen on the sibling frames (as scripts/experiments/segment_prior_study.py does).

  .venv/bin/python -I scripts/experiments/convention_pilot.py --runs res_lr1e3 res_s1 cnx_s dino_b \
      --out reports/convention_pilot_orig4.json
"""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent
SHIFTS = list(range(-4, 5))
HEAD_THRESHOLDS = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]


def iou_np(pred, truth):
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


def forward(w, b, z):
    """w (M, 2K+1), b (1), z (B, M, H, W) -> logits (B, 1, H, W). Tap j reads the row r + j - K."""
    k = (w.shape[1] - 1) // 2
    return F.conv2d(F.pad(z, (0, 0, k, k), mode="replicate"), w.view(1, w.shape[0], -1, 1)) + b


def loss_fn(out, y):
    """Soft Jaccard per image (the challenge averages IoU over images) plus a little cross-entropy."""
    p = torch.sigmoid(out)
    inter = (p * y).sum(dim=(1, 2, 3))
    total = p.sum(dim=(1, 2, 3)) + y.sum(dim=(1, 2, 3))
    return (1 - (inter + 1) / (total - inter + 1)).mean() + 0.1 * F.binary_cross_entropy_with_logits(out, y)


def fit(z, y, idx, w0, b0, lam, steps, lr, batch, gen, train_w=True):
    """Adam from (w0, b0) on the frames idx; lam pulls back to (w0, b0), scaled by 1 / number of frames."""
    w = w0.clone().requires_grad_(train_w)
    b = b0.clone().requires_grad_(True)
    opt = torch.optim.Adam([p for p in (w, b) if p.requires_grad], lr=lr)
    k = len(idx)
    for t in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * (1 - 0.9 * t / steps)
        j = idx if batch >= k else idx[torch.randperm(k, generator=gen)[:batch]]
        loss = loss_fn(forward(w, b, z[j]), y[j])
        if lam > 0:
            loss = loss + lam / k * (((w - w0) ** 2).sum() + 0.1 * ((b - b0) ** 2).sum())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return w.detach(), b.detach()


@torch.no_grad()
def iou_head(w, b, z, y, i, thresholds):
    p = torch.sigmoid(forward(w, b, z[i:i + 1]))
    truth = y[i:i + 1] > 0.5
    nt = int(truth.sum())
    out = []
    for t in thresholds:
        pred = p >= t
        tp = int((pred & truth).sum())
        d = int(pred.sum()) + nt - tp
        out.append(tp / d if d else 1.0)
    return out


def centre(w):
    """Mean row offset of a head's kernel, in rows (positive: the head reads below the output row)."""
    k = (w.shape[1] - 1) // 2
    off = torch.arange(-k, k + 1, device=w.device, dtype=w.dtype)
    return float((w * off).sum() / w.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="runs under runs/cv: the ensemble members")
    ap.add_argument("--masks", default=str(ROOT / "data/train/Expert-Mask-Images"))
    ap.add_argument("--list", default=str(ROOT / "splits/cv5/all.txt"))
    ap.add_argument("--folds", default=str(ROOT / "splits/cv5"))
    ap.add_argument("--base-threshold", type=float, default=0.25)
    ap.add_argument("--K", type=int, default=4, help="the kernel covers the rows -K .. K")
    ap.add_argument("--lams", type=float, nargs="+", default=[0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0])
    ap.add_argument("--global-steps", type=int, default=400)
    ap.add_argument("--context-steps", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(a.seed)
    gen = torch.Generator().manual_seed(a.seed)
    dev = torch.device("cuda")
    stems = [s for s in Path(a.list).read_text().split() if s]
    n, m = len(stems), len(a.runs)
    fold_of = {}
    for f in range(5):
        for s in (Path(a.folds) / "fold{}_val.txt".format(f)).read_text().split():
            fold_of[s] = f
    fold = np.array([fold_of[s] for s in stems])
    seg = [s.rsplit("_", 1)[0] for s in stems]
    members = defaultdict(list)
    for i, g in enumerate(seg):
        members[g].append(i)
    sibs = [[j for j in members[seg[i]] if j != i] for i in range(n)]
    has_sib = np.array([bool(x) for x in sibs])
    assert all(len({fold[j] for j in v}) == 1 for v in members.values()), "a segment is split over folds"

    prob = np.stack([np.stack([np.asarray(Image.open(ROOT / "runs/cv" / r / "oof" / (s + "_prob.png"))) for r in a.runs])
                     for s in stems])                                   # (n, m, H, W) uint8
    truth = np.stack([np.asarray(Image.open(Path(a.masks) / (s + ".png")).convert("L")) > 0 for s in stems])
    print("{} frames, {} segments, {} members {} | {} frames with a sibling | loaded in {:.0f} s".format(
        n, len(members), m, a.runs, int(has_sib.sum()), time.time() - t0), flush=True)

    per = {}                                                            # method -> IoU per frame

    # ---- reference rows: plain average, and a whole-row shift chosen on the sibling frames
    avg = prob.astype(np.float32).mean(axis=1) / 255.0
    grid = np.zeros((n, len(SHIFTS)))
    for i in range(n):
        pred = avg[i] >= a.base_threshold
        for si, s in enumerate(SHIFTS):
            grid[i, si] = iou_np(moved(pred, s), truth[i])
    s0 = SHIFTS.index(0)
    per["average"] = grid[:, s0].copy()
    pick = []
    for i in range(n):
        others = sibs[i] if sibs[i] else [j for j in range(n) if j != i]
        pick.append(int(np.argmax(grid[others].mean(axis=0))))
    per["average + row shift from siblings"] = np.array([grid[i, pick[i]] for i in range(n)])
    per["average + row shift, oracle"] = grid.max(axis=1)
    best_shift = np.array([SHIFTS[int(np.argmax(grid[i]))] for i in range(n)])
    del avg

    # ---- logits on the GPU
    z = torch.from_numpy(prob).to(dev).float().add_(0.5).div_(256.0)
    z = torch.log(z) - torch.log1p(-z)
    y = torch.from_numpy(truth).to(dev).float().unsqueeze(1)
    del prob

    # ---- global heads, one per fold, fitted on the other folds
    w_init = torch.zeros(m, 2 * a.K + 1, device=dev)
    w_init[:, a.K] = 1.0 / m
    b_init = torch.zeros(1, device=dev)
    glob = {}
    for f in range(5):
        tr = torch.tensor([i for i in range(n) if fold[i] != f])
        w, b = fit(z, y, tr, w_init, b_init, 0.0, a.global_steps, 0.02, 8, gen)
        table = np.array([iou_head(w, b, z, y, int(i), HEAD_THRESHOLDS) for i in tr])
        thr = HEAD_THRESHOLDS[int(np.argmax(table.mean(axis=0)))]
        glob[f] = (w, b, thr)
        print("global head, fold {}: threshold {:.2f}, IoU on its {} fitting frames {:.4f}, kernel centre {:+.2f} rows, "
              "member weights {}, bias {:+.2f}".format(f, thr, len(tr), table.mean(axis=0).max(), centre(w),
                                                       [round(float(v), 2) for v in w.sum(dim=1)], float(b)), flush=True)
    per["global head"] = np.array([iou_head(*glob[fold[i]][:2], z, y, i, [glob[fold[i]][2]])[0] for i in range(n)])

    # ---- context heads
    centres = {}
    for variant in ("bias only", "kernel"):
        for lam in a.lams:
            name = "context head ({}), lam {:g}".format(variant, lam)
            vals, cen = [], []
            for i in range(n):
                wg, bg, thr = glob[fold[i]]
                if not sibs[i]:
                    vals.append(per["global head"][i]), cen.append(centre(wg))
                    continue
                w, b = fit(z, y, torch.tensor(sibs[i]), wg, bg, lam, a.context_steps, 0.01, 10 ** 9, gen,
                           train_w=(variant == "kernel"))
                vals.append(iou_head(w, b, z, y, i, [thr])[0]), cen.append(centre(w))
            per[name] = np.array(vals)
            centres[name] = cen
            print("{:44s} {:.4f} | {:.0f} s".format(name, per[name].mean(), time.time() - t0), flush=True)
        # lam chosen for each fold on the frames of the other folds
        names = ["context head ({}), lam {:g}".format(variant, lam) for lam in a.lams]
        chosen, nested = {}, np.zeros(n)
        for f in range(5):
            sel = (fold != f) & has_sib
            chosen[f] = names[int(np.argmax([per[k][sel].mean() for k in names]))]
            nested[fold == f] = per[chosen[f]][fold == f]
        per["context head ({}), lam chosen on other folds".format(variant)] = nested
        print("{}: lam chosen per fold: {}".format(variant, [chosen[f].split("lam ")[1] for f in range(5)]), flush=True)

    # ---- oracle: fitted on the query's own label
    vals = []
    for i in range(n):
        wg, bg, thr = glob[fold[i]]
        w, b = fit(z, y, torch.tensor([i]), wg, bg, 0.0, a.context_steps, 0.01, 10 ** 9, gen)
        vals.append(iou_head(w, b, z, y, i, [thr])[0])
    per["context head (kernel), oracle"] = np.array(vals)

    # ---- report
    rng = np.random.default_rng(a.seed)
    seg_ids = list(members)

    def paired(x, ref):
        d = x - ref
        t = d.mean() / (d.std(ddof=1) / np.sqrt(n)) if d.std() > 0 else 0.0
        boots = []
        for _ in range(2000):                                           # resample whole flight segments
            idx = np.concatenate([members[seg_ids[k]] for k in rng.integers(0, len(seg_ids), len(seg_ids))])
            boots.append(d[idx].mean())
        lo, hi = np.percentile(boots, [2.5, 97.5])
        return {"mean": float(d.mean()), "t": float(t), "better": int((d > 0).sum()), "worse": int((d < 0).sum()),
                "ci95_by_segment": [float(lo), float(hi)]}

    summary = {}
    print("\n{:52s} {:>7s} {:>9s} {:>9s} | against the average | against the row shift from siblings".format(
        "method", "all 70", "sibling", "no sib."))
    for name, x in per.items():
        row = {"macro_iou": float(x.mean()), "with_sibling": float(x[has_sib].mean()),
               "without_sibling": float(x[~has_sib].mean()),
               "vs_average": paired(x, per["average"]),
               "vs_row_shift": paired(x, per["average + row shift from siblings"])}
        summary[name] = row
        va, vs = row["vs_average"], row["vs_row_shift"]
        print("{:52s} {:7.4f} {:9.4f} {:9.4f} | {:+.4f} t {:+5.1f} {:2d}/{:2d} [{:+.4f}, {:+.4f}] | "
              "{:+.4f} t {:+5.1f} {:2d}/{:2d} [{:+.4f}, {:+.4f}]".format(
                  name, row["macro_iou"], row["with_sibling"], row["without_sibling"],
                  va["mean"], va["t"], va["better"], va["worse"], *va["ci95_by_segment"],
                  vs["mean"], vs["t"], vs["better"], vs["worse"], *vs["ci95_by_segment"]), flush=True)

    key = "context head (kernel), lam chosen on other folds"
    nsib = np.array([len(x) for x in sibs])
    print("\ngain of '{}' over the average, by number of sibling frames:".format(key))
    by_k = {}
    for label, sel in (("0", nsib == 0), ("1", nsib == 1), ("2", nsib == 2), ("3 to 5", (nsib >= 3) & (nsib <= 5)),
                       ("6 or more", nsib >= 6)):
        if sel.any():
            by_k[label] = {"frames": int(sel.sum()), "gain": float((per[key] - per["average"])[sel].mean()),
                           "gain_row_shift": float((per["average + row shift from siblings"] - per["average"])[sel].mean())}
            print("  {:9s} siblings: {:2d} frames, context head {:+.4f}, row shift {:+.4f}".format(
                label, by_k[label]["frames"], by_k[label]["gain"], by_k[label]["gain_row_shift"]))

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({
        "runs": a.runs, "frames": stems, "segment": seg, "fold": fold.tolist(), "siblings": nsib.tolist(),
        "settings": {"K": a.K, "lams": a.lams, "global_steps": a.global_steps, "context_steps": a.context_steps,
                     "base_threshold": a.base_threshold, "seed": a.seed},
        "global_heads": {str(f): {"w": glob[f][0].tolist(), "b": float(glob[f][1]), "threshold": glob[f][2]}
                         for f in range(5)},
        "best_whole_row_shift_per_frame": best_shift.tolist(), "kernel_centres": centres,
        "per_frame": {k: v.tolist() for k, v in per.items()}, "summary": summary, "gain_by_siblings": by_k}, indent=1))
    print("\nwritten {} | {:.0f} s".format(a.out, time.time() - t0))


if __name__ == "__main__":
    main()
