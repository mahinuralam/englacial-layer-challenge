#!/usr/bin/env python3
"""Train a segmentation model (src/seg_models.py) for the englacial-layer challenge on large crops.

Differences from the starter baseline: full-height crops instead of 128x128 tiles, a residual Attention
U-Net with normalisation and an optional transformer bottleneck, AdamW with warm-up and cosine decay,
mixed precision, flips and intensity jitter, an exponential moving average of the weights, and
validation by full-frame inference with the challenge metrics (macro = mean over frames).

  .venv/bin/python -I scripts/train_seg.py --train-list splits/train.txt --val-list splits/val.txt --out runs/r1_a

Without --val-list (training on every frame) no validation is run and only last.pt is written.
--label-shifts FILE moves the expert masks by whole rows before training (scripts/make_label_shifts.py), so
that every flight segment uses one row convention; validation is then scored against the moved masks.
--lovasz W adds W times the Lovasz hinge, a surrogate of per-image IoU, to the loss.
"""
import argparse
import csv
import importlib.util
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
THRESHOLDS = (0.3, 0.4, 0.5)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_list(path):
    return [s for s in Path(path).read_text().split() if s]


def move_rows(mask, rows):
    """mask moved down by `rows` rows (up when negative); rows moved out of the frame are dropped."""
    if rows == 0:
        return mask
    out = np.zeros_like(mask)
    if rows > 0:
        out[rows:] = mask[:-rows]
    else:
        out[:rows] = mask[-rows:]
    return out


def load_frames(stems, image_dir, mask_dir, device, shifts=None):
    xs = [np.asarray(Image.open(Path(image_dir) / (s + ".png")).convert("L")) for s in stems]
    ys = [np.asarray(Image.open(Path(mask_dir) / (s + ".png")).convert("L")) > 0 for s in stems]
    if shifts:
        ys = [move_rows(y, int(shifts.get(s, 0))) for s, y in zip(stems, ys)]
    if len({x.shape for x in xs} | {y.shape for y in ys}) != 1:
        raise ValueError("all frames and masks must have one common size")
    return torch.from_numpy(np.stack(xs)).to(device), torch.from_numpy(np.stack(ys)).to(device)


def from_counts(tp, fp, fn):
    if tp + fp + fn == 0:
        return 1.0, 1.0, 1.0, 1.0
    return (tp / (tp + fp + fn), tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0,
            2 * tp / (2 * tp + fp + fn))


def summarise(per_image):
    m = np.array([from_counts(*c) for c in per_image]).mean(axis=0)
    mi = from_counts(*[int(v) for v in np.sum(per_image, axis=0)])
    return {"macro_iou": float(m[0]), "macro_p": float(m[1]), "macro_r": float(m[2]), "macro_f1": float(m[3]),
            "micro_iou": mi[0], "micro_p": mi[1], "micro_r": mi[2], "micro_f1": mi[3]}


class Sampler:
    """Random crops with flips and intensity jitter, built on the GPU.

    Extras, off by default and drawn from generators of their own, so that runs without them are unchanged:
    hstretch  the crop is taken from a window 1/hstretch to hstretch times as wide and resampled along the flight
              line (nearest column for image and mask alike, so a line keeps its thickness)
    mix       with this probability the right part of the crop comes from another frame
    noise     Gaussian noise on the grey value (0..1) with a standard deviation of up to this value
    """

    def __init__(self, models, x, y, crop_h, crop_w, augment, seed, hstretch=1.0, mix=0.0, noise=0.0):
        self.models, self.x, self.y = models, x, y
        self.h, self.w, self.augment = min(crop_h, x.shape[1]), min(crop_w, x.shape[2]), augment
        self.top, self.bottom = models.padding(x)
        self.gen = torch.Generator().manual_seed(seed)
        self.hstretch, self.mix, self.noise = hstretch, mix, noise
        self.gen2 = torch.Generator().manual_seed(seed + 1000003)
        self.gen_gpu = torch.Generator(device=x.device).manual_seed(seed + 2000003)

    def window(self, i, a, b, f, sw):
        """One crop of frame i: top row a, left column b, sw source columns resampled to the crop width, flipped if f."""
        cols = slice(b, b + sw)
        if sw != self.w:
            cols = b + torch.linspace(0, sw - 1, self.w, device=self.x.device).round().long()
        parts = [self.x[i, a:a + self.h][:, cols], self.y[i, a:a + self.h][:, cols], self.top[i, cols], self.bottom[i, cols]]
        return [p.flip(-1) for p in parts] if f else parts

    def source(self, full_w):
        """Left column and width of a source window for the extras."""
        sw = self.w
        if self.hstretch > 1:
            u = float(torch.rand(1, generator=self.gen2)) * 2 - 1
            sw = max(self.w // 2, min(full_w, int(round(self.w * self.hstretch ** u))))
        return int(torch.randint(0, full_w - sw + 1, (1,), generator=self.gen2)), sw

    def batch(self, size):
        n, full_h, full_w = self.x.shape
        idx = torch.randint(0, n, (size,), generator=self.gen).tolist()
        y0 = torch.randint(0, full_h - self.h + 1, (size,), generator=self.gen).tolist()
        x0 = torch.randint(0, full_w - self.w + 1, (size,), generator=self.gen).tolist()
        flip = (torch.rand(size, generator=self.gen) < 0.5).tolist()
        extras = self.augment and (self.hstretch > 1 or self.mix > 0)
        xs, ys, tops, bottoms = [], [], [], []
        for i, a, b, f in zip(idx, y0, x0, flip):
            if not extras:
                parts = self.window(i, a, b, f and self.augment, self.w)
            else:
                b1, sw1 = self.source(full_w)
                parts = self.window(i, a, b1, f, sw1)
                if self.mix > 0 and float(torch.rand(1, generator=self.gen2)) < self.mix:
                    j = int(torch.randint(0, n, (1,), generator=self.gen2))
                    b2, sw2 = self.source(full_w)
                    other = self.window(j, a, b2, bool(torch.rand(1, generator=self.gen2) < 0.5), sw2)
                    cut = int(torch.randint(self.w // 4, 3 * self.w // 4 + 1, (1,), generator=self.gen2))
                    parts = [torch.cat((p[..., :cut], q[..., cut:]), dim=-1) for p, q in zip(parts, other)]
            for store, p in zip((xs, ys, tops, bottoms), parts):
                store.append(p)
        xb, yb = torch.stack(xs), torch.stack(ys)
        grey = None
        if self.augment:
            r = torch.rand(size, 3, generator=self.gen).to(xb.device)
            gamma = torch.exp((r[:, 0] - 0.5) * 0.6).view(-1, 1, 1)
            contrast = (0.8 + 0.4 * r[:, 1]).view(-1, 1, 1)
            bright = ((r[:, 2] - 0.5) * 0.16).view(-1, 1, 1)
            g = (xb.float() / 255.0).clamp_min(1e-4) ** gamma
            g = ((g - 0.57) * contrast + 0.57 + bright).clamp(0.0, 1.0)
            if self.noise > 0:
                sd = (torch.rand(size, generator=self.gen2) * self.noise).to(xb.device).view(-1, 1, 1)
                g = (g + sd * torch.randn(g.shape, generator=self.gen_gpu, device=g.device)).clamp(0.0, 1.0)
            grey = torch.where(xb == 255, torch.ones_like(g), g)
        inp = self.models.prepare(xb, grey, torch.stack(tops), torch.stack(bottoms),
                                  torch.tensor(y0, device=xb.device), full_h)
        return inp, yb.float().unsqueeze(1)


def lovasz_hinge(logits, target):
    """Lovasz hinge (Berman et al., 2018): a convex surrogate of 1 - IoU, per image, then averaged."""
    losses = []
    for lg, tg in zip(logits.flatten(1), target.flatten(1)):
        errors, order = torch.sort(1.0 - lg * (2.0 * tg - 1.0), descending=True)
        tg = tg[order]
        total = tg.sum()
        jaccard = 1.0 - (total - tg.cumsum(0)) / (total + (1.0 - tg).cumsum(0))
        grad = torch.cat([jaccard[:1], jaccard[1:] - jaccard[:-1]])
        losses.append(torch.dot(F.relu(errors), grad))
    return torch.stack(losses).mean()


def loss_fn(logits, target, kind, lovasz=0.0):
    loss = F.binary_cross_entropy_with_logits(logits, target)
    if kind != "bce":
        prob = torch.sigmoid(logits)
        inter = (prob * target).sum(dim=(1, 2, 3))
        dice = 1.0 - (2.0 * inter + 1.0) / (prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1.0)  # per image
        loss = loss + dice.mean()
    if lovasz > 0:
        loss = loss + lovasz * lovasz_hinge(logits, target)
    return loss


class EMA:
    def __init__(self, model, decay):
        self.decay, self.n = decay, 0
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1 - d)
            else:
                self.shadow[k].copy_(v)


PRECISION = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": None}


def autocast(precision):
    """Mixed-precision context of the forward pass; fp32 switches it off."""
    return torch.amp.autocast("cuda", dtype=PRECISION[precision] or torch.float16, enabled=PRECISION[precision] is not None)


@torch.no_grad()
def evaluate(models, model, x, y, precision="fp16"):
    model.eval()
    per = {t: [] for t in THRESHOLDS}
    for i in range(0, len(x), 2):
        inp = models.prepare(x[i:i + 2]).contiguous(memory_format=torch.channels_last)
        with autocast(precision):
            logits = model(inp)
        prob = torch.sigmoid(logits.float())[:, 0]
        for j in range(prob.shape[0]):
            truth = y[i + j]
            for t in THRESHOLDS:
                p = prob[j] >= t
                per[t].append((int((p & truth).sum()), int((p & ~truth).sum()), int((~p & truth).sum())))
    return {t: summarise(per[t]) for t in THRESHOLDS}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", default=str(ROOT / "data/train/Raw-Images"))
    ap.add_argument("--masks", default=str(ROOT / "data/train/Expert-Mask-Images"))
    ap.add_argument("--train-list", required=True)
    ap.add_argument("--val-list")
    ap.add_argument("--models", default=str(ROOT / "src/seg_models.py"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", default="resattunet")
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--levels", type=int, default=6)
    ap.add_argument("--max-ch", type=int, default=512)
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--no-gates", action="store_true")
    ap.add_argument("--tf-layers", type=int, default=2)
    ap.add_argument("--variant", default="small", help="convnext_unet: tiny, small, base or large; dino_unet: "
                    "vits14_reg, vitb14_reg, vitl14_reg; sam2_unet: hiera_t, hiera_s, hiera_b+, hiera_l")
    ap.add_argument("--repo", default="facebook/dinov3-vitl16-pretrain-lvd1689m", help="dino3_unet: the DINOv3 "
                    "repository on Hugging Face; with --encoder-lr 0 the encoder is frozen and kept in half precision")
    ap.add_argument("--grad-checkpoint", action="store_true", help="sam2_unet: recompute encoder activations in the "
                    "backward pass (same result, less memory, slower)")
    ap.add_argument("--encoder-stages", type=int, default=4, help="convnext_unet: use only the first stages of the "
                    "encoder (3 leaves out the widest one and most of its parameters)")
    ap.add_argument("--drop-path", type=float, default=0.1)
    ap.add_argument("--dec-max", type=int, default=384)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--encoder-lr", type=float, default=1e-4)
    ap.add_argument("--crop-h", type=int, default=1024)
    ap.add_argument("--crop-w", type=int, default=896)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--iters", type=int, default=8000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--loss", choices=("bce_dice", "bce"), default="bce_dice")
    ap.add_argument("--lovasz", type=float, default=0.0, help="weight of the Lovasz hinge added to the loss")
    ap.add_argument("--lovasz-start", type=int, default=0, help="iteration from which the Lovasz hinge is added")
    ap.add_argument("--label-shifts", help="JSON from scripts/make_label_shifts.py: rows to move each mask down")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--aug-hstretch", type=float, default=1.0, help="largest factor by which a crop is stretched or "
                    "squeezed along the flight line (1 = off)")
    ap.add_argument("--aug-mix", type=float, default=0.0, help="probability that the right part of a crop comes "
                    "from another frame")
    ap.add_argument("--aug-noise", type=float, default=0.0, help="largest standard deviation of Gaussian noise added "
                    "to the grey value (grey in 0..1)")
    ap.add_argument("--rows", type=int, default=0, help="use only the top rows of every frame and mask (a multiple "
                    "of the network stride); 0 = whole frames")
    ap.add_argument("--precision", choices=("fp16", "bf16", "fp32"), default="fp16", help="forward pass: half "
                    "precision (fast; overflows when a network is trained far into fitting), bfloat16 (as fast, "
                    "no overflow), or single precision")
    ap.add_argument("--allow-overlap", action="store_true", help="let --val-list contain training frames: the "
                    "numbers logged then measure the fit to the training set, not accuracy on new frames")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    models = load_module(a.models, "seg_models")
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device("cuda")

    shifts = json.loads(Path(a.label_shifts).read_text())["label_shift"] if a.label_shifts else None
    xtr, ytr = load_frames(read_list(a.train_list), a.images, a.masks, device, shifts)
    if a.rows:  # train on the top rows only, as a submission built with make_submission.py --rows runs them
        xtr, ytr = xtr[:, :a.rows], ytr[:, :a.rows]
    val = None
    if a.val_list:
        if set(read_list(a.train_list)) & set(read_list(a.val_list)) and not a.allow_overlap:
            raise ValueError("train and validation lists overlap")
        val = load_frames(read_list(a.val_list), a.images, a.masks, device, shifts)
        if a.rows:
            val = (val[0][:, :a.rows], val[1][:, :a.rows])

    if a.arch == "convnext_unet":
        model_config = {"arch": a.arch, "variant": a.variant, "blocks": a.blocks, "gates": not a.no_gates,
                        "tf_layers": a.tf_layers, "drop_path": a.drop_path, "dec_max": a.dec_max}
        if a.encoder_stages != 4:
            model_config["stages"] = a.encoder_stages
    elif a.arch == "dino3_unet":
        model_config = {"arch": a.arch, "repo": a.repo, "frozen": a.encoder_lr == 0, "blocks": a.blocks,
                        "gates": not a.no_gates, "dec_max": a.dec_max}
    elif a.arch in ("dino_unet", "sam2_unet"):
        model_config = {"arch": a.arch, "variant": a.variant, "blocks": a.blocks, "gates": not a.no_gates,
                        "drop_path": a.drop_path, "dec_max": a.dec_max}
    else:
        model_config = {"arch": a.arch, "base": a.base, "levels": a.levels, "max_ch": a.max_ch, "blocks": a.blocks,
                        "gates": not a.no_gates, "tf_layers": a.tf_layers}
    stride = models.stride_of(model_config)
    if a.crop_h % stride or a.crop_w % stride:
        raise ValueError("crop size must be a multiple of {}".format(stride))
    model = models.build(model_config)
    encoder_params = []
    if a.arch == "convnext_unet":
        if not a.no_pretrained:  # ImageNet weights from torchvision; needed for training only, not for inference
            import torchvision
            torch.hub.set_dir(str(ROOT / "data" / "pretrained" / "hub"))  # keep downloads inside the project
            source =getattr(torchvision.models, "convnext_" + a.variant)(weights="DEFAULT")
            kept = {k: v for k, v in source.features.state_dict().items() if int(k.split(".")[0]) < len(model.features)}
            model.features.load_state_dict(kept, strict=True)
            del source
        encoder_params = list(model.features.parameters())
    if a.arch == "dino_unet":
        if not a.no_pretrained:  # DINOv2 weights published by Meta; needed for training only
            torch.hub.set_dir(str(ROOT / "data" / "pretrained" / "hub"))
            name = "dinov2_" + a.variant.replace("_reg", "")
            url = "https://dl.fbaipublicfiles.com/dinov2/{0}/{0}_reg4_pretrain.pth".format(name)
            state = torch.hub.load_state_dict_from_url(url, map_location="cpu", weights_only=True)
            model.vit.load_state_dict(state, strict=True)
            del state
        encoder_params = list(model.vit.parameters())
    if a.arch == "dino3_unet" and not model.frozen:      # the released weights are loaded when the model is built
        encoder_params = list(model.vit.parameters())
    if a.arch == "sam2_unet":
        if not a.no_pretrained:  # SAM 2.1 weights published by Meta; needed for training only
            torch.hub.set_dir(str(ROOT / "data" / "pretrained" / "hub"))
            name = {"hiera_t": "tiny", "hiera_s": "small", "hiera_b+": "base_plus", "hiera_l": "large"}[a.variant]
            url = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_{}.pt".format(name)
            state = torch.hub.load_state_dict_from_url(url, map_location="cpu", weights_only=True)["model"]
            prefix = "image_encoder.trunk."
            model.trunk.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}, strict=True)
            del state
        model.trunk.checkpoint = a.grad_checkpoint
        encoder_params = list(model.trunk.parameters())
    if a.arch == "dino3_unet" and a.grad_checkpoint and not model.frozen:
        model.vit.gradient_checkpointing_enable()   # ViT-L at 1024 x 896 and batch 4 does not fit in 32 GB otherwise
    if encoder_params and a.encoder_lr == 0:  # frozen encoder
        for p in encoder_params:
            p.requires_grad_(False)
    model = model.to(device).to(memory_format=torch.channels_last)
    ema_model = models.build(model_config).to(device).to(memory_format=torch.channels_last)
    ema = EMA(model, a.ema)
    encoder_ids = {id(p) for p in encoder_params}
    groups = [{"params": [p for p in model.parameters() if id(p) not in encoder_ids], "base_lr": a.lr}]
    if encoder_params:
        groups.append({"params": encoder_params, "base_lr": a.encoder_lr})
    optimiser = torch.optim.AdamW(groups, lr=a.lr, weight_decay=a.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=a.precision == "fp16")
    sampler = Sampler(models, xtr, ytr, a.crop_h, a.crop_w, not a.no_augment, a.seed, a.aug_hstretch, a.aug_mix,
                      a.aug_noise)

    def lr_at(it):
        """Multiplier of each group's base learning rate: linear warm-up, then cosine decay to 1 %."""
        if it < a.warmup:
            return (it + 1) / a.warmup
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (it - a.warmup) / max(1, a.iters - a.warmup)))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    config = dict(vars(a), model=model_config, parameters=sum(p.numel() for p in model.parameters()),
                  n_train=len(xtr), n_val=0 if val is None else len(val[0]), torch=torch.__version__,
                  gpu=torch.cuda.get_device_name(device))
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print(json.dumps(config), flush=True)

    fields = ["iter", "train_loss", "lr", "minutes"] + ["{}_{}".format(k, t) for t in THRESHOLDS
                                                         for k in ("macro_iou", "micro_iou", "macro_p", "macro_r")]
    log = (out / "log.csv").open("w", newline="")
    writer = csv.DictWriter(log, fieldnames=fields)
    writer.writeheader()

    def save(name, it, metrics):
        torch.save({"model": {k: v.detach().cpu() for k, v in ema.shadow.items()}, "config": model_config,
                    "iter": it, "metrics": metrics}, out / name)

    best = {"macro_iou": -1.0, "iter": 0}
    metrics = None
    running, n_running, n_bad, t0 = 0.0, 0, 0, time.time()
    model.train()
    for it in range(a.iters):
        for group in optimiser.param_groups:
            group["lr"] = group["base_lr"] * lr_at(it)
        inp, target = sampler.batch(a.batch_size)
        inp = inp.contiguous(memory_format=torch.channels_last)
        with autocast(a.precision):
            logits = model(inp)
        loss = loss_fn(logits.float(), target, a.loss, a.lovasz if it >= a.lovasz_start else 0.0)
        if not torch.isfinite(loss):
            # A half-precision overflow also corrupts the batch-norm statistics: go back to the averaged weights.
            n_bad += 1
            if n_bad > 20:
                raise RuntimeError("loss was not finite {} times; last at iteration {}".format(n_bad, it))
            print("iter {:6d} | non-finite loss, restoring the averaged weights ({} so far)".format(it + 1, n_bad), flush=True)
            model.load_state_dict(ema.shadow)
            optimiser.zero_grad(set_to_none=True)
            continue
        optimiser.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimiser)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimiser)
        scaler.update()
        ema.update(model)
        running += float(loss.detach())
        n_running += 1

        if (it + 1) % a.eval_every == 0 or it + 1 == a.iters:
            row = {"iter": it + 1, "train_loss": round(running / n_running, 5), "lr": round(a.lr * lr_at(it), 7),
                   "minutes": round((time.time() - t0) / 60, 2)}
            line = "iter {:6d} | loss {:.4f} | {:.1f} min".format(it + 1, running / n_running, row["minutes"])
            running, n_running = 0.0, 0
            metrics = None
            if val is not None:
                ema_model.load_state_dict(ema.shadow)
                res = evaluate(models, ema_model, *val, precision=a.precision)
                metrics = res[0.5]
                for t in THRESHOLDS:
                    for k in ("macro_iou", "micro_iou", "macro_p", "macro_r"):
                        row["{}_{}".format(k, t)] = round(res[t][k], 5)
                improved = metrics["macro_iou"] > best["macro_iou"]
                if improved:
                    best = dict(metrics, iter=it + 1)
                    save("best.pt", it + 1, metrics)
                line += " | val macro IoU {:.4f} (P {:.3f} R {:.3f}) micro {:.4f} | @0.4 {:.4f} @0.3 {:.4f}{}".format(
                    metrics["macro_iou"], metrics["macro_p"], metrics["macro_r"], metrics["micro_iou"],
                    res[0.4]["macro_iou"], res[0.3]["macro_iou"], " *" if improved else "")
                model.train()
            writer.writerow(row)
            log.flush()
            print(line, flush=True)
    log.close()
    save("last.pt", a.iters, metrics)
    summary = {"best": best, "last": metrics, "minutes": round((time.time() - t0) / 60, 1)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("done | " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
