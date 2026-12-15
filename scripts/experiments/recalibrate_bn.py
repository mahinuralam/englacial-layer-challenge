#!/usr/bin/env python3
"""Round a checkpoint's weights as a submission stores them, then re-estimate its batch-norm statistics.

Rounding the weights to a few bits shifts the activations a little, so the running mean and variance kept by
every BatchNorm layer no longer fit. This script loads the checkpoint with rounded weights, runs training
crops through it without any learning, lets the BatchNorm layers average the statistics they see, and writes
a checkpoint with the rounded weights and the new statistics. Packing that checkpoint with the same --bits
reproduces the same codes, so make_submission.py can be run on it directly.

Crops are taken as the submission will run the frames: --rows (top rows only) and --crop-w (window width).

  .venv/bin/python -I scripts/experiments/recalibrate_bn.py --ckpt runs/final/res_fit_small/last.pt --bits 5 --rows 672 \
      --crop-w 512 --out runs/final/res_fit_small/last_q5.pt
"""
import argparse
import importlib.util
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent.parent


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bits", type=int, choices=(8, 7, 6, 5, 4), default=5)
    ap.add_argument("--images", default=str(ROOT / "data/train/Raw-Images"))
    ap.add_argument("--masks", default=str(ROOT / "data/train/Expert-Mask-Images"))
    ap.add_argument("--train-list", default=str(ROOT / "splits/cv5/all.txt"))
    ap.add_argument("--rows", type=int, default=0)
    ap.add_argument("--crop-w", type=int, default=896)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--batches", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    models = load_module(ROOT / "src" / "seg_models.py", "seg_models")
    trainer = load_module(ROOT / "scripts" / "train_seg.py", "train_seg")
    device = torch.device("cuda")
    ckpt = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    net = models.build(ckpt["config"])
    rounded = models.unpack_state(models.pack_state(ckpt["model"], a.bits))
    net.load_state_dict(rounded)
    net = net.to(device)

    norms = [m for m in net.modules() if isinstance(m, nn.BatchNorm2d)]
    for m in norms:
        m.reset_running_stats()
        m.momentum = None            # plain average over all the batches seen
    x, y = trainer.load_frames(trainer.read_list(a.train_list), a.images, a.masks, device)
    if a.rows:
        x, y = x[:, :a.rows], y[:, :a.rows]
    sampler = trainer.Sampler(models, x, y, x.shape[1], a.crop_w, False, a.seed)
    net.train()
    with torch.no_grad():
        for _ in range(a.batches):
            inp, _ = sampler.batch(a.batch_size)
            net(inp)
    net.eval()
    state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    again = models.unpack_state(models.pack_state(state, a.bits))
    worst = max(float((again[k].float() - state[k].float()).abs().max()) for k in state
                if state[k].is_floating_point() and state[k].dim() >= 2 and state[k].shape[0] > 1 and state[k].numel() >= 4096)
    torch.save({"model": state, "config": ckpt["config"], "iter": ckpt.get("iter"), "metrics": None,
                "rounded_bits": a.bits}, a.out)
    print("{} BatchNorm layers re-estimated over {} batches of {} crops ({}x{}) | weights rounded to {} bits "
          "(packing again changes a weight by at most {:.2e}) | wrote {}".format(
              len(norms), a.batches, a.batch_size, x.shape[1], min(a.crop_w, x.shape[2]), a.bits, worst, a.out))


if __name__ == "__main__":
    main()
