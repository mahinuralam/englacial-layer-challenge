#!/usr/bin/env python3
"""Save a picture of augmented training crops with their masks, to check that image and mask stay aligned.

Each row is one crop: the whole crop at half size with the mask in red, then a full-size detail without and
with the mask. The detail is centred on the middle of the crop, where a splice of two frames is most likely.

  .venv/bin/python -I scripts/experiments/show_augment.py --list splits/cv5/fold0_train.txt --aug-hstretch 1.4 --aug-mix 1 \
      --aug-noise 0.05 --out runs/augment_test/check.png
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def overlay(grey, mask):
    rgb = np.repeat((grey * 255).astype(np.uint8)[..., None], 3, axis=2)
    rgb[mask] = (0.4 * rgb[mask] + 0.6 * np.array([255, 0, 0])).astype(np.uint8)
    return rgb


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", default=str(ROOT / "data/train/Raw-Images"))
    ap.add_argument("--masks", default=str(ROOT / "data/train/Expert-Mask-Images"))
    ap.add_argument("--list", required=True)
    ap.add_argument("--frames", type=int, default=12, help="use only the first frames of the list")
    ap.add_argument("--aug-hstretch", type=float, default=1.0)
    ap.add_argument("--aug-mix", type=float, default=0.0)
    ap.add_argument("--aug-noise", type=float, default=0.0)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ts = load_module(ROOT / "scripts/train_seg.py", "train_seg")
    models = load_module(ROOT / "src/seg_models.py", "seg_models")
    device = torch.device("cuda")
    x, y = ts.load_frames(ts.read_list(a.list)[:a.frames], a.images, a.masks, device)
    sampler = ts.Sampler(models, x, y, 1024, 896, True, a.seed, a.aug_hstretch, a.aug_mix, a.aug_noise)
    inp, target = sampler.batch(a.samples)
    grey = (inp[:, 0] * models.GREY_STD + models.GREY_MEAN).clamp(0, 1).cpu().numpy()
    mask = target[:, 0].cpu().numpy() > 0.5
    rows = []
    for g, m in zip(grey, mask):
        whole = overlay(g, m)[::2, ::2]
        r = np.flatnonzero(m.any(axis=1))
        r0 = int(np.clip((r[len(r) // 2] if len(r) else 256) - 128, 0, g.shape[0] - 256))
        c0 = g.shape[1] // 2 - 224
        det_g, det_m = g[r0:r0 + 256, c0:c0 + 448], m[r0:r0 + 256, c0:c0 + 448]
        plain = np.repeat((det_g * 255).astype(np.uint8)[..., None], 3, axis=2)
        detail = np.concatenate([plain, np.full((256, 6, 3), 255, np.uint8), overlay(det_g, det_m)], axis=1)
        detail = np.concatenate([detail, np.full((whole.shape[0] - 256, detail.shape[1], 3), 255, np.uint8)], axis=0)
        rows.append(np.concatenate([whole, np.full((whole.shape[0], 6, 3), 255, np.uint8), detail], axis=1))
        print("sample: label share {:.2%}, detail rows {}-{}".format(m.mean(), r0, r0 + 256))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(rows, axis=0)).save(a.out)
    print("written", a.out)


if __name__ == "__main__":
    main()
