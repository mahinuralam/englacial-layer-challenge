#!/usr/bin/env python3
"""Predict masks with one or several checkpoints from train_seg.py.

Probabilities are averaged over the checkpoints and, with --tta, over the left-right flipped frame.
Writes <stem>_pred.png (0/255) and, with --save-prob, <stem>_prob.png (probability x 255).

  .venv/bin/python -I scripts/predict_seg.py --ckpt runs/r1_a_tf2/last.pt --list splits/val.txt --out runs/r1_a_tf2/pred --tta
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@torch.no_grad()
def probability(models, nets, strides, image, device, tta, wdiv=1, rows=0, half=True):
    """image: uint8 (H,W) -> float32 probability (H,W)."""
    full = image.shape
    if rows and image.shape[0] > rows:  # only the top rows go through the networks; nothing is predicted below
        image = image[:rows]
    h, w = image.shape
    s = max(strides)
    x = torch.from_numpy(image).to(device)[None]
    ph, pw = (-h) % s, (-w) % s
    if pw:
        x = F.pad(x[None].float(), (0, pw, 0, 0), mode="replicate")[0].to(torch.uint8)
    if ph:
        x = F.pad(x, (0, 0, 0, ph), value=255)          # extra rows look like the white bottom padding
    total = torch.zeros(x.shape[1:], device=device)
    n = 0
    for net in nets:
        for flip in ((False, True) if tta else (False,)):
            xi = x.flip(-1) if flip else x
            inp = models.prepare(xi).contiguous(memory_format=torch.channels_last)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=half and device.type == "cuda"):
                if wdiv > 1:  # cheaper pass: the input averaged over wdiv columns, the logits stretched back
                    logits = net(F.avg_pool2d(inp, (1, wdiv)).contiguous(memory_format=torch.channels_last))
                    logits = F.interpolate(logits.float(), size=inp.shape[-2:], mode="bilinear", align_corners=False)
                else:
                    logits = net(inp)
            p = torch.sigmoid(logits.float())[0, 0]
            total += p.flip(-1) if flip else p
            n += 1
    prob = np.zeros(full, np.float32)
    prob[:h] = (total / n)[:h, :w].cpu().numpy()
    return prob


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--images", default=str(ROOT / "data/train/Raw-Images"))
    ap.add_argument("--list", help="text file of stems; default: every PNG in --images")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default=str(ROOT / "src/seg_models.py"))
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--save-prob", action="store_true")
    ap.add_argument("--wdiv", type=int, default=1, help="run the network on the frame averaged over this many "
                    "columns (2 or 4: a half or a quarter of the cost) and stretch the result back")
    ap.add_argument("--weight-codes", choices=("uniform", "lloyd"), default="uniform",
                    help="how --weight-bits of 8 or fewer rounds the weights (see pack_state)")
    ap.add_argument("--fp32", action="store_true", help="single precision on the GPU (half precision overflows for "
                    "networks trained far into fitting); this is what the submission's model.py does")
    ap.add_argument("--rows", type=int, default=0, help="run only the top rows of each frame (a multiple of 32); "
                    "0 = the whole frame")
    ap.add_argument("--weight-bits", type=int, choices=(32, 16, 8, 7, 6, 5, 4), default=32,
                    help="round the weights as a submission file stores them (16 or 8 bits) before predicting")
    a = ap.parse_args()

    models = load_module(a.models, "seg_models")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nets, strides = [], []
    for path in a.ckpt:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        net = models.build(ckpt["config"])
        state = ckpt["model"] if a.weight_bits == 32 else models.unpack_state(models.pack_state(ckpt["model"], a.weight_bits, a.weight_codes))
        net.load_state_dict(state)
        nets.append(net.to(device).to(memory_format=torch.channels_last).eval())
        strides.append(models.stride_of(ckpt["config"]))

    if a.list:
        stems = [s for s in Path(a.list).read_text().split() if s]
    else:
        stems = sorted(p.stem for p in Path(a.images).glob("*.png"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for stem in stems:
        image = np.asarray(Image.open(Path(a.images) / (stem + ".png")).convert("L"))
        prob = probability(models, nets, strides, image, device, a.tta, a.wdiv, a.rows, not a.fp32)
        Image.fromarray((prob >= a.threshold).astype(np.uint8) * 255).save(out / (stem + "_pred.png"))
        if a.save_prob:
            Image.fromarray(np.rint(prob * 255).astype(np.uint8)).save(out / (stem + "_prob.png"))
    print("wrote {} masks to {}".format(len(stems), out))


if __name__ == "__main__":
    main()
