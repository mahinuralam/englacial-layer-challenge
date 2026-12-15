#!/usr/bin/env python3
"""Where does a trained baseline lose IoU? Error diagnosis on a list of frames.

Predicts probability maps with the starter kit's own sliding-window predict(), then measures
  threshold   IoU / precision / recall over a sweep of thresholds (macro = per-image mean, micro = pooled)
  thickness   vertical run lengths of the predicted lines (the labels are 2 pixels thick)
  tolerance   precision and recall when a pixel counts as a hit within k rows of the other mask
  fp_kind     what the false positives are: near misses, columns without labels, below / above / between labels
  shift       IoU after moving the predictions by whole rows (one shift for all, and the best shift per image)
  thinning    IoU after reducing every predicted line to its 2 strongest consecutive rows

  .venv/bin/python -I scripts/experiments/diagnose_predictions.py --weights runs/baseline_bce_dice/weights/model.pt \
      --starter starter_kit/baseline_model.py --images data/train/Raw-Images \
      --masks data/train/Expert-Mask-Images --list splits/val.txt --out runs/baseline_bce_dice/diagnosis_val.json
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import maximum_filter1d

THRESHOLDS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9]
TOLERANCES = [0, 1, 2, 3, 5, 10]
SHIFTS = [-3, -2, -1, 0, 1, 2, 3]


def load_starter(path):
    spec = importlib.util.spec_from_file_location("starter_baseline_model", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def counts(pred, truth):
    return int((pred & truth).sum()), int((pred & ~truth).sum()), int((~pred & truth).sum())


def from_counts(tp, fp, fn):
    if tp + fp + fn == 0:
        return 1.0, 1.0, 1.0
    return tp / (tp + fp + fn), (tp / (tp + fp) if tp + fp else 0.0), (tp / (tp + fn) if tp + fn else 0.0)


def summarise(per_image):
    """per_image: list of (tp, fp, fn). Returns macro and micro IoU / precision / recall."""
    m = np.array([from_counts(*c) for c in per_image])
    tot = np.sum(per_image, axis=0)
    mi = from_counts(*[int(v) for v in tot])
    return {"macro_iou": float(m[:, 0].mean()), "macro_p": float(m[:, 1].mean()), "macro_r": float(m[:, 2].mean()),
            "micro_iou": mi[0], "micro_p": mi[1], "micro_r": mi[2]}


def run_lengths(mask):
    p = np.zeros((mask.shape[0] + 2, mask.shape[1]), np.int8)
    p[1:-1] = mask
    d = np.diff(p, axis=0).T
    return np.nonzero(d == -1)[1] - np.nonzero(d == 1)[1]


def dilate_rows(mask, k):
    if k == 0:
        return mask
    return maximum_filter1d(mask.astype(np.uint8), size=2 * k + 1, axis=0, mode="constant") > 0


def shift_rows(mask, k):
    out = np.zeros_like(mask)
    if k > 0:
        out[k:] = mask[:-k]
    elif k < 0:
        out[:k] = mask[-k:]
    else:
        out[:] = mask
    return out


def thin(prob, pred):
    """Every predicted vertical run -> the 2 consecutive rows with the highest summed probability."""
    pair = prob[:-1] + prob[1:]                       # pair starting at row r covers rows r and r+1
    single = pred.copy()
    single[1:] &= ~pred[:-1]
    single[:-1] &= ~pred[1:]
    cand = (pred[:-1] & pred[1:]) | single[:-1] | single[1:]
    s = np.where(cand, pair, -np.inf).astype(np.float32)
    up = np.full_like(s, -np.inf)
    up[1:] = s[:-1]
    down = np.full_like(s, -np.inf)
    down[:-1] = s[1:]
    keep = cand & (s >= up) & (s > down)
    out = np.zeros_like(pred)
    out[:-1] |= keep
    out[1:] |= keep
    return out


def fp_kinds(pred, truth):
    """Pixel counts of false positives by kind (mutually exclusive, in this order)."""
    fp = pred & ~truth
    near = fp & dilate_rows(truth, 2)
    rest = fp & ~near
    has = truth.any(axis=0)
    rows = np.arange(truth.shape[0])[:, None]
    first = np.where(has, truth.argmax(axis=0), 0)[None, :]
    last = np.where(has, truth.shape[0] - 1 - truth[::-1].argmax(axis=0), 0)[None, :]
    no_label_col = rest & ~has[None, :]
    below = rest & has[None, :] & (rows > last)
    above = rest & has[None, :] & (rows < first)
    between = rest & has[None, :] & (rows >= first) & (rows <= last)
    return {"near_miss_within_2_rows": int(near.sum()), "column_without_labels": int(no_label_col.sum()),
            "below_deepest_label": int(below.sum()), "above_shallowest_label": int(above.sum()),
            "between_labels": int(between.sum()), "all": int(fp.sum())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--starter", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--list", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threshold", type=float, default=0.5, help="operating threshold for the detailed analyses")
    a = ap.parse_args()

    starter = load_starter(a.starter)
    torch.backends.cudnn.enabled = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(a.weights, map_location="cpu", weights_only=True)
    model = starter.AttentionUNet(ckpt["base_filters"]).to(device)
    model.load_state_dict(ckpt["model"])
    patch = int(ckpt["patch_size"])

    stems = [s for s in Path(a.list).read_text().split() if s]
    probs, truths = [], []
    for stem in stems:
        img = np.asarray(Image.open(Path(a.images) / (stem + ".png")).convert("L"))
        truths.append(np.asarray(Image.open(Path(a.masks) / (stem + ".png")).convert("L")) > 0)
        probs.append(starter.predict(model, img, device, patch, patch // 2, 32))

    res = {"n_images": len(stems), "operating_threshold": a.threshold}

    res["threshold"] = {str(t): summarise([counts(p >= t, y) for p, y in zip(probs, truths)]) for t in THRESHOLDS}

    preds = [p >= a.threshold for p in probs]
    rl = np.concatenate([run_lengths(p) for p in preds])
    rt = np.concatenate([run_lengths(y) for y in truths])
    res["thickness"] = {
        "pred_mean": float(rl.mean()) if len(rl) else 0.0, "truth_mean": float(rt.mean()),
        "pred_share_by_length": {str(k): float((rl == k).mean()) for k in (1, 2, 3, 4, 5)} | {">=6": float((rl >= 6).mean())},
        "truth_share_by_length": {str(k): float((rt == k).mean()) for k in (1, 2, 3, 4, 5)} | {">=6": float((rt >= 6).mean())},
        "pred_runs": int(len(rl)), "truth_runs": int(len(rt))}

    tol = {}
    for k in TOLERANCES:
        hit_p = sum(int((p & dilate_rows(y, k)).sum()) for p, y in zip(preds, truths))
        hit_r = sum(int((y & dilate_rows(p, k)).sum()) for p, y in zip(preds, truths))
        tol[str(k)] = {"precision": hit_p / max(1, sum(int(p.sum()) for p in preds)),
                       "recall": hit_r / max(1, sum(int(y.sum()) for y in truths))}
    res["tolerance_rows"] = tol

    kinds = {}
    for p, y in zip(preds, truths):
        for k, v in fp_kinds(p, y).items():
            kinds[k] = kinds.get(k, 0) + v
    res["fp_kind_share"] = {k: v / max(1, kinds["all"]) for k, v in kinds.items() if k != "all"}

    per_shift = {k: [counts(shift_rows(p, k), y) for p, y in zip(preds, truths)] for k in SHIFTS}
    iou = np.array([[from_counts(*c)[0] for c in per_shift[k]] for k in SHIFTS])  # shifts x images
    res["shift_rows"] = {"macro_iou_by_shift": {str(k): float(iou[i].mean()) for i, k in enumerate(SHIFTS)},
                         "micro_iou_by_shift": {str(k): summarise(per_shift[k])["micro_iou"] for k in SHIFTS},
                         "macro_iou_best_shift_per_image": float(iou.max(axis=0).mean()),
                         "best_shift_per_image": {s: int(SHIFTS[j]) for s, j in zip(stems, iou.argmax(axis=0))}}

    res["thinning"] = {str(t): summarise([counts(thin(p, p >= t), y) for p, y in zip(probs, truths)])
                       for t in (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5)}

    Path(a.out).write_text(json.dumps(res, indent=2))

    print("threshold sweep (macro IoU P R | micro IoU P R)")
    for t in THRESHOLDS:
        s = res["threshold"][str(t)]
        print("  {:.2f}  {:.4f} {:.3f} {:.3f} | {:.4f} {:.3f} {:.3f}".format(
            t, s["macro_iou"], s["macro_p"], s["macro_r"], s["micro_iou"], s["micro_p"], s["micro_r"]))
    th = res["thickness"]
    print("thickness at {:.2f}: predicted mean {:.2f} rows, labels {:.2f}".format(a.threshold, th["pred_mean"], th["truth_mean"]))
    print("  predicted share by length", {k: round(v, 3) for k, v in th["pred_share_by_length"].items()})
    print("  label share by length    ", {k: round(v, 3) for k, v in th["truth_share_by_length"].items()})
    print("tolerance (rows: precision recall)")
    for k in TOLERANCES:
        print("  +-{:2d}  {:.3f} {:.3f}".format(k, tol[str(k)]["precision"], tol[str(k)]["recall"]))
    print("false positives by kind", {k: round(v, 3) for k, v in res["fp_kind_share"].items()})
    sh = res["shift_rows"]
    print("shift (rows, + = down): macro IoU", {k: round(v, 4) for k, v in sh["macro_iou_by_shift"].items()})
    print("  micro IoU", {k: round(v, 4) for k, v in sh["micro_iou_by_shift"].items()})
    print("  best shift per image -> macro IoU {:.4f}; shifts {}".format(
        sh["macro_iou_best_shift_per_image"], list(sh["best_shift_per_image"].values())))
    print("thinning to 2 rows (threshold: macro IoU P R | micro IoU P R)")
    for t, s in res["thinning"].items():
        print("  {}  {:.4f} {:.3f} {:.3f} | {:.4f} {:.3f} {:.3f}".format(
            t, s["macro_iou"], s["macro_p"], s["macro_r"], s["micro_iou"], s["micro_p"], s["micro_r"]))


if __name__ == "__main__":
    main()
