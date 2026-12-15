#!/usr/bin/env python3
"""Peak GPU memory and speed of a few training steps of the two networks of the submission, by batch size
and with cuDNN's algorithm search on or off. Used to say what the notebook needs on a smaller GPU.

  .venv/bin/python -I scripts/experiments/measure_train_memory.py
"""
import importlib.util
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    models, train = load(ROOT / "src/seg_models.py", "seg_models"), load(ROOT / "scripts/train_seg.py", "train_seg")
    device = torch.device("cuda")
    stems = (ROOT / "splits/train.txt").read_text().split()[:8]
    x, y = train.load_frames(stems, ROOT / "data/train/Raw-Images", ROOT / "data/train/Expert-Mask-Images", device)
    configs = {"unet": {"arch": "resattunet", "base": 32, "levels": 6, "max_ch": 256, "blocks": 2, "gates": True, "tf_layers": 2},
               "convnext": {"arch": "convnext_unet", "variant": "tiny", "blocks": 2, "gates": True, "tf_layers": 0,
                            "drop_path": 0.1, "dec_max": 384, "stages": 3}}
    for benchmark in (True, False):
        for name, config in configs.items():
            for batch in (4, 2, 1):
                torch.backends.cudnn.benchmark = benchmark
                torch.manual_seed(0)
                model = models.build(config).to(device).to(memory_format=torch.channels_last)
                optimiser = torch.optim.AdamW(model.parameters(), lr=1e-4)
                scaler = torch.amp.GradScaler("cuda")
                sampler = train.Sampler(models, x, y, 1024, 896, True, 0)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                times = []
                for it in range(12):
                    t0 = time.time()
                    inp, target = sampler.batch(batch)
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        logits = model(inp.contiguous(memory_format=torch.channels_last))
                    loss = train.loss_fn(logits.float(), target, "bce_dice")
                    optimiser.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.step(optimiser)
                    scaler.update()
                    torch.cuda.synchronize()
                    times.append(time.time() - t0)
                print("benchmark {!s:5} | {:8s} | batch {} | peak allocated {:5.1f} GB, reserved {:5.1f} GB | {:.3f} s per step".format(
                    benchmark, name, batch, torch.cuda.max_memory_allocated() / 2 ** 30,
                    torch.cuda.max_memory_reserved() / 2 ** 30, float(np.median(times[4:]))), flush=True)
                del model, optimiser, scaler, sampler
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
