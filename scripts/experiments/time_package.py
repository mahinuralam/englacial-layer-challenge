#!/usr/bin/env python3
"""Time the parts of a generated submission (submissions/<name>/model.py + model.pt) on this machine.

Reports the fixed costs (reading the weights file, building each network, moving it to the device) and the
seconds of one pass of each network over a whole frame, as model.py runs it (cuDNN disabled).

  .venv/bin/python -I scripts/experiments/time_package.py --name ens4_aligned_q8_v2 [--device cpu]
"""
import argparse
import importlib.util
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--image", default=str(ROOT / "data/train/Raw-Images/Data_20120411_02_003.png"))
    a = ap.parse_args()
    folder = ROOT / "submissions" / a.name
    t = time.time()
    spec = importlib.util.spec_from_file_location("package_model", str(folder / "model.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    device = torch.device(a.device)
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    t = time.time()
    pack = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    print("read the weights file: {:.2f} s".format(time.time() - t))
    image = np.asarray(Image.open(a.image).convert("L"))
    x = torch.from_numpy(np.array(image)).to(device)[None]
    sync()
    inp = m.prepare(x)
    for i, item in enumerate(pack["models"]):
        t = time.time()
        net = m.build(item["config"])
        t_build = time.time() - t
        t = time.time()
        net.load_state_dict(m.unpack_state(item["state"]))
        t_unpack = time.time() - t
        t = time.time()
        net = net.to(device).eval()
        sync()
        t_move = time.time() - t
        times = []
        with torch.no_grad():
            for _ in range(4):
                t = time.time()
                torch.sigmoid(net(inp))[0, 0].cpu()
                sync()
                times.append(time.time() - t)
        print("network {} ({}, {:.1f} M parameters): build {:.2f} s, unpack and load {:.2f} s, to device {:.2f} s | "
              "one pass: first {:.3f} s, then {:.3f} s".format(
                  i, item["config"]["arch"], sum(p.numel() for p in net.parameters()) / 1e6, t_build, t_unpack,
                  t_move, times[0], float(np.median(times[1:]))))
        del net


if __name__ == "__main__":
    main()
