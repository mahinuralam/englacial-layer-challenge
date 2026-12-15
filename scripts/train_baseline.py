#!/usr/bin/env python3
"""Train the starter-kit Attention U-Net (the challenge baseline) on a fixed train/validation split.

The starter kit ships the model and the inference code but not its training script. This script
fills that gap with the settings the starter kit documents in how_to_run_the_code.txt:
patch 128, base filters 32, batch 2, learning rate 1e-4, up to 300 epochs, patience 30.

What the starter kit does not document, and is therefore a choice made here:
  optimiser   Adam, constant learning rate
  loss        binary cross-entropy + soft Dice (--loss bce gives plain cross-entropy)
  patches     every image cut into non-overlapping 128x128 tiles (1024x1408 -> 8 x 11 = 88), no augmentation
  validation  the fixed list given by --val-list (the starter kit used 2 folds instead)
  selection   the epoch with the best validation IoU (threshold 0.5, all validation pixels pooled)

The model class is imported from starter_kit/baseline_model.py, so the saved checkpoint
({"model", "base_filters", "patch_size"}) loads in the starter kit's model.py unchanged.

  .venv/bin/python -I scripts/train_baseline.py \
      --images data/train/Raw-Images --masks data/train/Expert-Mask-Images \
      --train-list splits/train.txt --val-list splits/val.txt \
      --starter starter_kit/baseline_model.py --out runs/baseline_bce_dice
"""
import argparse
import csv
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def load_starter(path):
    """Import starter_kit/baseline_model.py by file path (works with python -I)."""
    spec = importlib.util.spec_from_file_location("starter_baseline_model", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_list(path):
    return [s for s in Path(path).read_text().split() if s]


def starts(length, patch):
    pos = list(range(0, length - patch + 1, patch))
    return pos if pos[-1] == length - patch else pos + [length - patch]


def load_tiles(stems, image_dir, mask_dir, patch):
    """All non-overlapping patch x patch tiles of the listed images: uint8 radargram, bool mask."""
    xs, ys = [], []
    for stem in stems:
        img = np.asarray(Image.open(Path(image_dir) / (stem + ".png")).convert("L"))
        msk = np.asarray(Image.open(Path(mask_dir) / (stem + ".png")).convert("L")) > 0
        if img.shape != msk.shape:
            raise ValueError("size mismatch for {}: {} vs {}".format(stem, img.shape, msk.shape))
        for y in starts(img.shape[0], patch):
            for x in starts(img.shape[1], patch):
                xs.append(img[y:y + patch, x:x + patch])
                ys.append(msk[y:y + patch, x:x + patch])
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


def loss_fn(logits, target, kind):
    bce = F.binary_cross_entropy_with_logits(logits, target)
    if kind == "bce":
        return bce
    prob = torch.sigmoid(logits)
    dice = 1.0 - (2.0 * (prob * target).sum() + 1.0) / (prob.sum() + target.sum() + 1.0)
    return bce + dice


def batch_of(x, y, idx):
    return x[idx].float().div_(255.0).unsqueeze(1), y[idx].float().unsqueeze(1)


@torch.no_grad()
def evaluate(model, x, y, kind, batch):
    """Mean loss (same batch size as training) and pooled pixel metrics at threshold 0.5."""
    model.eval()
    total = torch.zeros((), device=x.device)
    tp = fp = fn = 0
    n_batches = 0
    for i in range(0, len(x), batch):
        xb, yb = batch_of(x, y, slice(i, i + batch))
        logits = model(xb)
        total += loss_fn(logits, yb, kind)
        n_batches += 1
        pred = logits >= 0  # sigmoid(logit) >= 0.5
        truth = yb > 0.5
        tp += int((pred & truth).sum())
        fp += int((pred & ~truth).sum())
        fn += int((~pred & truth).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 1.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0
    return {"loss": float(total) / n_batches, "iou": iou, "precision": precision, "recall": recall,
            "f1": f1, "pred_fg": (tp + fp) / y.numel()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--train-list", required=True, help="text file, one image stem per line")
    ap.add_argument("--val-list", required=True)
    ap.add_argument("--starter", required=True, help="path to starter_kit/baseline_model.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--patch-size", type=int, default=128)
    ap.add_argument("--base-filters", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--loss", choices=("bce_dice", "bce"), default="bce_dice")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    starter = load_starter(a.starter)
    torch.backends.cudnn.enabled = True  # the starter kit switches cuDNN off for the scoring server only
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device(a.device)

    train_stems, val_stems = read_list(a.train_list), read_list(a.val_list)
    if set(train_stems) & set(val_stems):
        raise ValueError("train and validation lists overlap")
    xtr, ytr = load_tiles(train_stems, a.images, a.masks, a.patch_size)
    xva, yva = load_tiles(val_stems, a.images, a.masks, a.patch_size)
    xtr, ytr, xva, yva = xtr.to(device), ytr.to(device), xva.to(device), yva.to(device)

    model = starter.AttentionUNet(a.base_filters).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=a.lr)
    n_params = sum(p.numel() for p in model.parameters())

    out = Path(a.out)
    (out / "weights").mkdir(parents=True, exist_ok=True)
    config = dict(vars(a), n_train_images=len(train_stems), n_val_images=len(val_stems),
                  n_train_tiles=len(xtr), n_val_tiles=len(xva), parameters=n_params,
                  train_fg_fraction=float(ytr.float().mean()), val_fg_fraction=float(yva.float().mean()),
                  torch=torch.__version__,
                  gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu")
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print(json.dumps(config), flush=True)

    fields = ["epoch", "train_loss", "val_loss", "val_iou", "val_precision", "val_recall", "val_f1",
              "val_pred_fg", "seconds"]
    log = (out / "log.csv").open("w", newline="")
    writer = csv.DictWriter(log, fieldnames=fields)
    writer.writeheader()

    generator = torch.Generator().manual_seed(a.seed)
    best = {"val_iou": -1.0, "epoch": 0, "val_loss": float("inf")}
    t_start = time.time()
    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(xtr), generator=generator).to(device)
        running = torch.zeros((), device=device)
        n_batches = 0
        for i in range(0, len(perm), a.batch_size):
            xb, yb = batch_of(xtr, ytr, perm[i:i + a.batch_size])
            loss = loss_fn(model(xb), yb, a.loss)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            running += loss.detach()
            n_batches += 1
        val = evaluate(model, xva, yva, a.loss, a.batch_size)
        row = {"epoch": epoch, "train_loss": round(float(running) / n_batches, 6),
               "val_loss": round(val["loss"], 6), "val_iou": round(val["iou"], 6),
               "val_precision": round(val["precision"], 6), "val_recall": round(val["recall"], 6),
               "val_f1": round(val["f1"], 6), "val_pred_fg": round(val["pred_fg"], 6),
               "seconds": round(time.time() - t0, 1)}
        writer.writerow(row)
        log.flush()
        # While nothing is predicted yet (IoU 0), a falling validation loss still counts as progress.
        improved = val["iou"] > best["val_iou"] or (
            val["iou"] == 0.0 and best["val_iou"] == 0.0 and val["loss"] < best["val_loss"])
        if improved:
            best = {"val_iou": val["iou"], "epoch": epoch, "val_precision": val["precision"],
                    "val_recall": val["recall"], "val_f1": val["f1"], "val_loss": val["loss"]}
            torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "base_filters": a.base_filters, "patch_size": a.patch_size},
                       out / "weights" / "model.pt")
            (out / "best.json").write_text(json.dumps(best, indent=2))
        print("epoch {:3d} | train {:.4f} | val {:.4f} | IoU {:.4f} P {:.4f} R {:.4f} F1 {:.4f} | "
              "pred fg {:.2%} | {:.0f}s{}".format(epoch, row["train_loss"], val["loss"], val["iou"],
                                                 val["precision"], val["recall"], val["f1"],
                                                 val["pred_fg"], row["seconds"], " *" if improved else ""),
              flush=True)
        if epoch - best["epoch"] >= a.patience:
            print("early stop: no validation IoU improvement for {} epochs".format(a.patience), flush=True)
            break
    log.close()
    best["epochs_run"] = epoch
    best["minutes"] = round((time.time() - t_start) / 60, 1)
    (out / "best.json").write_text(json.dumps(best, indent=2))
    print("done | best epoch {} | val IoU {:.4f} | {} min".format(best["epoch"], best["val_iou"], best["minutes"]),
          flush=True)


if __name__ == "__main__":
    main()
