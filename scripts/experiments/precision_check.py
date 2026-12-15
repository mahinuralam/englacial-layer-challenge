#!/usr/bin/env python3
"""Score a checkpoint on the training frames with the forward pass in bfloat16, half and single precision.

A network trained far into fitting can depend on the arithmetic it was trained with; the submission runs in
single precision, so that is the number that counts.

  .venv/bin/python -I scripts/experiments/precision_check.py --ckpt runs/final/res_fit_small/last.pt --rows 672
"""
import argparse
import importlib.util
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent.parent


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--rows", type=int, default=0)
    ap.add_argument("--list", default=str(ROOT / "splits/cv5/all.txt"))
    a = ap.parse_args()
    models = load_module(ROOT / "src" / "seg_models.py", "seg_models")
    trainer = load_module(ROOT / "scripts" / "train_seg.py", "train_seg")
    device = torch.device("cuda")
    ckpt = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    net = models.build(ckpt["config"])
    net.load_state_dict(ckpt["model"])
    net = net.to(device).to(memory_format=torch.channels_last)
    x, y = trainer.load_frames(trainer.read_list(a.list), str(ROOT / "data/train/Raw-Images"),
                               str(ROOT / "data/train/Expert-Mask-Images"), device)
    if a.rows:
        x, y = x[:, :a.rows], y[:, :a.rows]
    for precision in ("bf16", "fp16", "fp32"):
        res = trainer.evaluate(models, net, x, y, precision)[0.5]
        print("{}: macro IoU {:.4f} P {:.4f} R {:.4f} F1 {:.4f}".format(
            precision, res["macro_iou"], res["macro_p"], res["macro_r"], res["macro_f1"]))
    torch.backends.cudnn.enabled = False
    res = trainer.evaluate(models, net, x, y, "fp32")[0.5]
    print("fp32, cuDNN off (as the submission runs): macro IoU {:.4f} F1 {:.4f}".format(res["macro_iou"], res["macro_f1"]))


if __name__ == "__main__":
    main()
