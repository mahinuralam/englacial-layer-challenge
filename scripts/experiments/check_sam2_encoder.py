#!/usr/bin/env python3
"""Check the plain-PyTorch SAM 2.1 encoder (Hiera) in src/seg_models.py.

  1. the released trunk weights load strictly;
  2. with --reference, the stage outputs equal those of Meta's own implementation (the `sam2` package must be
     importable; it is used for this comparison only, never for training or inference);
  3. half precision gives finite features close to single precision on a real radargram;
  4. memory and time of one training step of the full Sam2UNet at the training crop and batch size.

  .venv/bin/python -I scripts/experiments/check_sam2_encoder.py --variant hiera_b+ --reference
"""
import argparse
import importlib.util
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent
NAMES = {"hiera_t": "tiny", "hiera_s": "small", "hiera_b+": "base_plus", "hiera_l": "large"}


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="hiera_b+", choices=sorted(NAMES))
    ap.add_argument("--models", default=str(ROOT / "src/seg_models.py"))
    ap.add_argument("--images", default=str(ROOT / "data/train/Raw-Images"))
    ap.add_argument("--reference", action="store_true", help="compare with the official sam2 package")
    ap.add_argument("--crop", type=int, nargs=2, default=[1024, 896])
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-checkpoint", action="store_true")
    a = ap.parse_args()

    models = load_module(a.models, "seg_models")
    device = torch.device("cuda")
    torch.hub.set_dir(str(ROOT / "data" / "pretrained" / "hub"))
    url = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_{}.pt".format(NAMES[a.variant])
    state = torch.hub.load_state_dict_from_url(url, map_location="cpu", weights_only=True)["model"]
    prefix = "image_encoder.trunk."
    trunk_state = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    del state

    trunk = models.Hiera(a.variant)
    trunk.load_state_dict(trunk_state, strict=True)
    trunk = trunk.to(device).eval()
    print("{}: {} tensors loaded strictly, {:.1f} M parameters, stage widths {}".format(
        a.variant, len(trunk_state), sum(p.numel() for p in trunk.parameters()) / 1e6, trunk.dims))

    if a.reference:
        from sam2.modeling.backbones.hieradet import Hiera as Official
        dim, heads, stages, global_blocks, windows, grid = models.HIERA[a.variant]
        ref = Official(embed_dim=dim, num_heads=heads, stages=stages, global_att_blocks=global_blocks,
                       window_pos_embed_bkg_spatial_size=(grid, grid), window_spec=windows)
        ref.load_state_dict(trunk_state, strict=True)
        ref = ref.to(device).eval()
        gen = torch.Generator().manual_seed(0)
        for size in ((1024, 1024), tuple(a.crop), (1024, 1408)):
            x = torch.randn(1, 3, *size, generator=gen).to(device)
            with torch.no_grad():
                ours, theirs = trunk(x), ref(x)
            worst = max(float((o - t).abs().max() / t.abs().max()) for o, t in zip(ours, theirs))
            print("  input {}x{}: {} stages, shapes {} | largest difference from the official encoder {:.2e} "
                  "(relative to the largest activation)".format(
                      size[0], size[1], len(ours), [tuple(o.shape[1:]) for o in ours], worst))
            assert [o.shape for o in ours] == [t.shape for t in theirs]
        del ref

    stems = sorted(p.stem for p in Path(a.images).glob("*.png"))[:a.batch_size]
    frames = np.stack([np.asarray(Image.open(Path(a.images) / (s + ".png")).convert("L")) for s in stems])
    x = torch.from_numpy(frames).to(device)[:, :a.crop[0], :a.crop[1]]
    inp = models.prepare(x)
    mean = torch.tensor(models.IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(models.IMAGENET_STD, device=device).view(1, 3, 1, 1)
    rgb = (inp[:, :1] * models.GREY_STD + models.GREY_MEAN - mean) / std
    with torch.no_grad():
        full = trunk(rgb)
        low = {}
        for name, dtype in (("float16", torch.float16), ("bfloat16", torch.bfloat16)):
            with torch.amp.autocast("cuda", dtype=dtype):
                low[name] = trunk(rgb)
    for i, f in enumerate(full):
        line = "  radargram, stage {}: largest activation {:7.1f}, mean {:6.3f}".format(
            i, float(f.abs().max()), float(f.abs().mean()))
        for name, outs in low.items():
            h = outs[i].float()
            cos = F.cosine_similarity(f, h, dim=1)             # per position, over the channels
            line += " | {}: finite {}, cosine with single precision mean {:.4f} / lowest {:.4f}".format(
                name, bool(torch.isfinite(h).all()), float(cos.mean()), float(cos.min()))
        print(line)
    del trunk, full, low

    config = {"arch": "sam2_unet", "variant": a.variant}
    net = models.build(config)
    net.trunk.load_state_dict(trunk_state, strict=True)
    net.trunk.checkpoint = a.grad_checkpoint
    net = net.to(device).to(memory_format=torch.channels_last).train()
    optimiser = torch.optim.AdamW(net.parameters(), lr=1e-5)
    scaler = torch.amp.GradScaler("cuda")
    target = torch.zeros(a.batch_size, 1, *a.crop, device=device)
    inp = inp.contiguous(memory_format=torch.channels_last)
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(6):
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = net(inp)
        loss = F.binary_cross_entropy_with_logits(logits.float(), target)
        optimiser.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimiser)
        scaler.update()
        torch.cuda.synchronize()
        times.append(time.time() - t0)
    print("  Sam2UNet: {:.1f} M parameters | output {} | loss {:.4f} finite: {} | training step {:.2f} s at batch {} "
          "{}x{} | peak memory {:.1f} GB".format(
              sum(p.numel() for p in net.parameters()) / 1e6, tuple(logits.shape), float(loss),
              bool(torch.isfinite(loss)), float(np.median(times[2:])), a.batch_size, a.crop[0], a.crop[1],
              torch.cuda.max_memory_allocated() / 2 ** 30))
    net.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        whole = models.prepare(torch.from_numpy(frames[:1]).to(device)).contiguous(memory_format=torch.channels_last)
        print("  whole frame {} -> output {}".format(tuple(whole.shape), tuple(net(whole).shape)))


if __name__ == "__main__":
    main()
