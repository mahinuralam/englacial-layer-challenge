"""Segmentation models for the englacial-layer challenge.

Plain PyTorch only (torch, no other package), so this file can be pasted into the submission's model.py.
Inference has to run on PyTorch 1.6 and Python 3.6 (the Codabench image codalab/codalab-legacy:gpu): no
F.scaled_dot_product_attention, torch.autocast, Tensor.tile or newer constructor options without a fallback.
build(config) returns a model from the "model" dict stored in every checkpoint.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

GREY_MEAN, GREY_STD = 0.57, 0.18


def padding(x):
    """White rows above and below the data, per column. x: uint8 (B,H,W) -> two long tensors (B,W)."""
    white = (x == 255).long()
    return white.cumprod(dim=1).sum(dim=1), white.flip(1).cumprod(dim=1).sum(dim=1)


def prepare(x, grey=None, top=None, bottom=None, row0=None, height=None):
    """uint8 radargrams (B,H,W) -> network input (B,3,H,W).

    Channels: standardised grey, valid-data mask, depth in rows below the top padding (divided by 256).
    grey: optional augmented grey in [0,1]. top/bottom/row0/height describe a crop of a taller frame.
    """
    b, h, _ = x.shape
    if top is None:
        top, bottom = padding(x)
    height = h if height is None else height
    rows = torch.arange(h, device=x.device).view(1, h, 1)
    if row0 is not None:
        rows = rows + row0.view(b, 1, 1)
    top, bottom = top.unsqueeze(1), bottom.unsqueeze(1)
    valid = (rows >= top) & (rows < height - bottom)
    depth = ((rows - top).float() / 256.0).clamp(-0.5, 4.0)
    g = x.float() / 255.0 if grey is None else grey
    return torch.stack(((g - GREY_MEAN) / GREY_STD, valid.float(), depth), dim=1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.n1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.n2 = nn.BatchNorm2d(cout)
        self.skip = None if cin == cout else nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = F.relu(self.n1(self.c1(x)), inplace=True)
        y = self.n2(self.c2(y))
        return F.relu(y + (x if self.skip is None else self.skip(x)), inplace=True)


class AttentionGate(nn.Module):
    """Additive attention gate of Attention U-Net: the decoder feature decides which skip pixels pass."""

    def __init__(self, skip_ch, gate_ch, mid_ch):
        super().__init__()
        self.skip = nn.Conv2d(skip_ch, mid_ch, 1)
        self.gate = nn.Conv2d(gate_ch, mid_ch, 1)
        self.psi = nn.Conv2d(mid_ch, 1, 1)

    def forward(self, skip, gating):
        return skip * torch.sigmoid(self.psi(F.relu(self.skip(skip) + self.gate(gating))))


def pos2d(h, w, c, device):
    """Fixed 2-D sine/cosine position code, (1, h*w, c). c must be divisible by 4."""
    d = c // 4
    f = torch.exp(-math.log(10000.0) * torch.arange(d, device=device, dtype=torch.float32) / d)
    py = torch.arange(h, device=device, dtype=torch.float32)[:, None] * f[None]
    px = torch.arange(w, device=device, dtype=torch.float32)[:, None] * f[None]
    pe = torch.cat((py.sin()[:, None].expand(h, w, d), py.cos()[:, None].expand(h, w, d),
                    px.sin()[None].expand(h, w, d), px.cos()[None].expand(h, w, d)), dim=-1)
    return pe.reshape(1, h * w, 4 * d)


def attend(q, k, v):
    """Scaled dot-product attention. q: (B,heads,Nq,C), k and v: (B,heads,Nk,C) -> (B,heads,Nq,C).

    Uses the built-in function where PyTorch has one (2.0 and newer); otherwise the same arithmetic written
    out, a few heads at a time so that the attention matrix stays near half a gigabyte.
    """
    if hasattr(F, "scaled_dot_product_attention") and not FORCE_PLAIN_ATTENTION:
        return F.scaled_dot_product_attention(q, k, v)
    scale = q.shape[-1] ** -0.5
    step = max(1, (1 << 27) // (q.shape[0] * q.shape[2] * k.shape[2]))
    out = []
    for i in range(0, q.shape[1], step):
        weights = torch.matmul(q[:, i:i + step] * scale, k[:, i:i + step].transpose(-2, -1)).softmax(dim=-1)
        out.append(torch.matmul(weights, v[:, i:i + step]))
    return torch.cat(out, dim=1)


FORCE_PLAIN_ATTENTION = False  # set to True to test the written-out attention on a new PyTorch


class SelfAttention(nn.Module):
    """Multi-head self-attention; parameters named and laid out as in nn.MultiheadAttention."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.in_proj_weight = nn.Parameter(torch.empty(3 * dim, dim))
        self.in_proj_bias = nn.Parameter(torch.zeros(3 * dim))
        self.out_proj = nn.Linear(dim, dim)
        nn.init.xavier_uniform_(self.in_proj_weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x):
        b, n, c = x.shape
        qkv = F.linear(x, self.in_proj_weight, self.in_proj_bias)
        q, k, v = qkv.reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        return self.out_proj(attend(q, k, v).transpose(1, 2).reshape(b, n, c))


class EncoderLayer(nn.Module):
    """Pre-norm transformer encoder layer (GELU, no dropout). Same arithmetic and parameter names as
    nn.TransformerEncoderLayer(norm_first=True), without the constructor options that old PyTorch lacks."""

    def __init__(self, dim, heads):
        super().__init__()
        self.self_attn = SelfAttention(dim, heads)
        self.linear1 = nn.Linear(dim, 2 * dim)
        self.linear2 = nn.Linear(2 * dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x):
        x = x + self.self_attn(self.norm1(x))
        return x + self.linear2(F.gelu(self.linear1(self.norm2(x))))


class GlobalContext(nn.Module):
    """Transformer encoder layers over the bottleneck feature map: every position sees the whole frame."""

    def __init__(self, ch, layers, heads=8):
        super().__init__()
        self.layers = nn.ModuleList([EncoderLayer(ch, heads) for _ in range(layers)])

    def tokens(self, x):
        b, c, h, w = x.shape
        t = x.float().flatten(2).transpose(1, 2)
        t = t + pos2d(h, w, c, x.device)
        for layer in self.layers:
            t = layer(t)
        return t.transpose(1, 2).reshape(b, c, h, w)

    def forward(self, x):
        if hasattr(torch, "autocast"):  # training with mixed precision: attention overflows in half precision
            with torch.autocast(device_type=x.device.type, enabled=False):
                t = self.tokens(x)
        else:
            t = self.tokens(x)
        return x + t.to(x.dtype)


class ResAttUNet(nn.Module):
    """Residual Attention U-Net with an optional transformer bottleneck.

    levels counts the resolutions (levels - 1 poolings); channels double from base up to max_ch.
    """

    def __init__(self, in_ch=3, base=32, levels=6, max_ch=512, blocks=2, gates=True, tf_layers=2, prior=0.027):
        super().__init__()
        ch = [min(base * 2 ** i, max_ch) for i in range(levels)]
        self.enc = nn.ModuleList()
        for i in range(levels):
            cin = in_ch if i == 0 else ch[i - 1]
            self.enc.append(nn.Sequential(ResBlock(cin, ch[i]), *[ResBlock(ch[i], ch[i]) for _ in range(blocks - 1)]))
        self.context = GlobalContext(ch[-1], tf_layers) if tf_layers > 0 else None
        self.gates = nn.ModuleList([AttentionGate(ch[i], ch[i + 1], max(ch[i] // 2, 8)) for i in range(levels - 2, -1, -1)]) if gates else None
        self.dec = nn.ModuleList([
            nn.Sequential(ResBlock(ch[i] + ch[i + 1], ch[i]), *[ResBlock(ch[i], ch[i]) for _ in range(blocks - 1)])
            for i in range(levels - 2, -1, -1)])
        self.out = nn.Conv2d(ch[0], 1, 1)
        nn.init.constant_(self.out.bias, math.log(prior / (1 - prior)))  # start at the label frequency

    def forward(self, x):
        skips = []
        for i, block in enumerate(self.enc):
            x = block(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        skips.pop()
        if self.context is not None:
            x = self.context(x)
        for j, dec in enumerate(self.dec):
            skip = skips[-j - 1]
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            if self.gates is not None:
                skip = self.gates[j](skip, x)
            x = dec(torch.cat((skip, x), dim=1))
        return self.out(x)


class LayerNorm2d(nn.LayerNorm):
    def forward(self, x):
        x = F.layer_norm(x.permute(0, 2, 3, 1), self.normalized_shape, self.weight, self.bias, self.eps)
        return x.permute(0, 3, 1, 2)


class Permute(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.dims = dims

    def forward(self, x):
        return x.permute(*self.dims)


class CNBlock(nn.Module):
    """ConvNeXt block; module names match torchvision so its ImageNet weights load directly."""

    def __init__(self, dim, drop):
        super().__init__()
        self.block = nn.Sequential(nn.Conv2d(dim, dim, 7, padding=3, groups=dim), Permute((0, 2, 3, 1)),
                                   nn.LayerNorm(dim, eps=1e-6), nn.Linear(dim, 4 * dim), nn.GELU(),
                                   nn.Linear(4 * dim, dim), Permute((0, 3, 1, 2)))
        self.layer_scale = nn.Parameter(torch.ones(dim, 1, 1) * 1e-6)
        self.drop = drop

    def forward(self, x):
        y = self.layer_scale * self.block(x)
        if self.training and self.drop > 0:
            keep = torch.rand(x.shape[0], 1, 1, 1, device=x.device) >= self.drop
            y = y * keep.to(y.dtype) / (1 - self.drop)
        return x + y


CONVNEXT = {"tiny": ((96, 192, 384, 768), (3, 3, 9, 3)), "small": ((96, 192, 384, 768), (3, 3, 27, 3)),
            "base": ((128, 256, 512, 1024), (3, 3, 27, 3)), "large": ((192, 384, 768, 1536), (3, 3, 27, 3))}
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def grey_as_rgb(x):
    """First channel of the network input (standardised grey) -> three channels with ImageNet statistics."""
    mean = x.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (x[:, :1] * GREY_STD + GREY_MEAN - mean) / std


def convnext_features(variant, drop_path, stages=4):
    """ConvNeXt feature extractor; stages < 4 leaves out the last, widest stages (most of the parameters)."""
    dims, depths = CONVNEXT[variant]
    dims, depths = dims[:stages], depths[:stages]
    total, k = sum(depths), 0
    layers = [nn.Sequential(nn.Conv2d(3, dims[0], 4, stride=4), LayerNorm2d(dims[0], eps=1e-6))]
    for i in range(stages):
        blocks = []
        for _ in range(depths[i]):
            blocks.append(CNBlock(dims[i], drop_path * k / (total - 1)))
            k += 1
        layers.append(nn.Sequential(*blocks))
        if i < stages - 1:
            layers.append(nn.Sequential(LayerNorm2d(dims[i], eps=1e-6), nn.Conv2d(dims[i], dims[i + 1], 2, stride=2)))
    return nn.Sequential(*layers)


class ConvNeXtUNet(nn.Module):
    """Attention U-Net decoder on a ConvNeXt encoder (ImageNet weights), with two extra full-resolution levels.

    ConvNeXt starts at 1/4 resolution, too coarse for 2-pixel lines, so two residual levels trained from
    scratch supply the 1/1 and 1/2 skip features. Encoder outputs: 1/1, 1/2 (scratch), 1/4 .. 1/32 (ConvNeXt).
    """

    def __init__(self, variant="small", in_ch=3, fine=(32, 64), blocks=2, gates=True, tf_layers=0,
                 drop_path=0.1, dec_max=384, prior=0.027, stages=4):
        super().__init__()
        dims = CONVNEXT[variant][0][:stages]
        self.features = convnext_features(variant, drop_path, stages)
        self.fine0 = nn.Sequential(ResBlock(in_ch, fine[0]), ResBlock(fine[0], fine[0]))
        self.fine1 = nn.Sequential(ResBlock(fine[0], fine[1]), ResBlock(fine[1], fine[1]))
        enc = [fine[0], fine[1], *dims]
        dec = [min(c, dec_max) for c in enc[:-1]]
        below = dec[1:] + [enc[-1]]                                   # channels arriving from the level below
        self.context = GlobalContext(dims[-1], tf_layers) if tf_layers > 0 else None
        order = range(len(dec) - 1, -1, -1)
        self.gates = nn.ModuleList([AttentionGate(enc[i], below[i], max(enc[i] // 2, 8)) for i in order]) if gates else None
        self.dec = nn.ModuleList([
            nn.Sequential(ResBlock(enc[i] + below[i], dec[i]), *[ResBlock(dec[i], dec[i]) for _ in range(blocks - 1)])
            for i in order])
        self.out = nn.Conv2d(dec[0], 1, 1)
        nn.init.constant_(self.out.bias, math.log(prior / (1 - prior)))

    def forward(self, x):
        f0 = self.fine0(x)
        skips = [f0, self.fine1(F.max_pool2d(f0, 2))]
        y = grey_as_rgb(x)
        for i, layer in enumerate(self.features):
            y = layer(y)
            if i % 2 == 1:
                skips.append(y)
        x = skips.pop()
        if self.context is not None:
            x = self.context(x)
        for j, dec in enumerate(self.dec):
            skip = skips[-j - 1]
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            if self.gates is not None:
                skip = self.gates[j](skip, x)
            x = dec(torch.cat((skip, x), dim=1))
        return self.out(x)


class DinoAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        x = attend(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(b, n, c))


class LayerScale(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim) * 1e-5)

    def forward(self, x):
        return x * self.gamma


class DinoMlp(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * 4)
        self.fc2 = nn.Linear(dim * 4, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class DinoBlock(nn.Module):
    def __init__(self, dim, heads, drop):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = DinoAttention(dim, heads)
        self.ls1 = LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = DinoMlp(dim)
        self.ls2 = LayerScale(dim)
        self.drop = drop

    def path(self, y):
        if self.training and self.drop > 0:
            keep = torch.rand(y.shape[0], 1, 1, device=y.device) >= self.drop
            y = y * keep.to(y.dtype) / (1 - self.drop)
        return y

    def forward(self, x):
        x = x + self.path(self.ls1(self.attn(self.norm1(x))))
        return x + self.path(self.ls2(self.mlp(self.norm2(x))))


class PatchEmbed(nn.Module):
    def __init__(self, dim, patch):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, patch, stride=patch)


DINOV2 = {"vits14_reg": (384, 12, 6), "vitb14_reg": (768, 12, 12), "vitl14_reg": (1024, 24, 16)}


class DinoViT(nn.Module):
    """DINOv2 vision transformer with 4 register tokens; parameter names match the released weights."""

    def __init__(self, dim, depth, heads, drop_path=0.0, patch=14, grid=37, registers=4):
        super().__init__()
        self.patch, self.registers, self.dim = patch, registers, dim
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + grid * grid, dim))
        self.register_tokens = nn.Parameter(torch.zeros(1, registers, dim))
        self.mask_token = nn.Parameter(torch.zeros(1, dim))        # unused; kept so the released weights load strictly
        self.patch_embed = PatchEmbed(dim, patch)
        self.blocks = nn.ModuleList([DinoBlock(dim, heads, drop_path * i / max(1, depth - 1)) for i in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)

    def positions(self, h, w):
        n = self.pos_embed.shape[1] - 1
        g = int(round(math.sqrt(n)))
        grid = self.pos_embed[:, 1:].reshape(1, g, g, self.dim).permute(0, 3, 1, 2)
        grid = F.interpolate(grid.float(), size=(h, w), mode="bicubic", align_corners=False)
        return torch.cat((self.pos_embed[:, :1], grid.permute(0, 2, 3, 1).reshape(1, h * w, self.dim)), dim=1)

    def forward(self, x, take):
        """x: (B,3,H,W) with H and W multiples of the patch size. Returns the feature maps after the blocks in take."""
        b = x.shape[0]
        h, w = x.shape[2] // self.patch, x.shape[3] // self.patch
        t = self.patch_embed.proj(x).flatten(2).transpose(1, 2)
        t = torch.cat((self.cls_token.expand(b, -1, -1).to(t.dtype), t), dim=1) + self.positions(h, w).to(t.dtype)
        t = torch.cat((t[:, :1], self.register_tokens.expand(b, -1, -1).to(t.dtype), t[:, 1:]), dim=1)
        outs = []
        for i, block in enumerate(self.blocks):
            t = block(t)
            if i in take:
                outs.append(self.norm(t)[:, 1 + self.registers:].transpose(1, 2).reshape(b, self.dim, h, w))
        return outs


class DinoUNet(nn.Module):
    """Attention U-Net decoder on a DINOv2 transformer, with two extra full-resolution levels.

    Four transformer depths are projected and resampled to 1/4 .. 1/32 resolution (as in DPT); two residual
    levels trained from scratch supply the 1/1 and 1/2 skip features that 2-pixel lines need.
    """

    def __init__(self, variant="vitb14_reg", in_ch=3, fine=(32, 64), pyramid=(128, 256, 384, 512), blocks=2,
                 gates=True, drop_path=0.1, dec_max=384, prior=0.027):
        super().__init__()
        dim, depth, heads = DINOV2[variant]
        self.vit = DinoViT(dim, depth, heads, drop_path)
        self.take = tuple(depth * (i + 1) // 4 - 1 for i in range(4))
        self.proj = nn.ModuleList([nn.Conv2d(dim, c, 1) for c in pyramid])
        self.smooth = nn.ModuleList([ResBlock(c, c) for c in pyramid])
        self.fine0 = nn.Sequential(ResBlock(in_ch, fine[0]), ResBlock(fine[0], fine[0]))
        self.fine1 = nn.Sequential(ResBlock(fine[0], fine[1]), ResBlock(fine[1], fine[1]))
        enc = [fine[0], fine[1], *pyramid]
        dec = [min(c, dec_max) for c in enc[:-1]]
        below = dec[1:] + [enc[-1]]
        order = range(len(dec) - 1, -1, -1)
        self.gates = nn.ModuleList([AttentionGate(enc[i], below[i], max(enc[i] // 2, 8)) for i in order]) if gates else None
        self.dec = nn.ModuleList([
            nn.Sequential(ResBlock(enc[i] + below[i], dec[i]), *[ResBlock(dec[i], dec[i]) for _ in range(blocks - 1)])
            for i in order])
        self.out = nn.Conv2d(dec[0], 1, 1)
        nn.init.constant_(self.out.bias, math.log(prior / (1 - prior)))

    def forward(self, x):
        h, w = x.shape[-2:]
        f0 = self.fine0(x)
        skips = [f0, self.fine1(F.max_pool2d(f0, 2))]
        rgb = grey_as_rgb(x)
        p = self.vit.patch
        rgb = F.interpolate(rgb, size=(round(h / p) * p, round(w / p) * p), mode="bilinear", align_corners=False)
        for i, feat in enumerate(self.vit(rgb, self.take)):
            feat = F.interpolate(self.proj[i](feat), size=(h // (4 << i), w // (4 << i)), mode="bilinear", align_corners=False)
            skips.append(self.smooth[i](feat))
        x = skips.pop()
        for j, dec in enumerate(self.dec):
            skip = skips[-j - 1]
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            if self.gates is not None:
                skip = self.gates[j](skip, x)
            x = dec(torch.cat((skip, x), dim=1))
        return self.out(x)


_DINO3_FROZEN = {}


def dino3_encoder(repo, frozen):
    """DINOv3 backbone from Hugging Face (needs the transformers package and access to the gated repository).

    Training and cross-validation only: this part is not plain PyTorch and cannot go into a submission.
    A frozen encoder is loaded once per process in half precision and shared by every model built on it.
    """
    from pathlib import Path
    from transformers import AutoModel
    cache = str(Path(__file__).resolve().parent.parent / "data" / "pretrained" / "hf")
    if not frozen:
        return AutoModel.from_pretrained(repo, cache_dir=cache)
    if repo not in _DINO3_FROZEN:
        enc = AutoModel.from_pretrained(repo, cache_dir=cache, torch_dtype=torch.float16)
        _DINO3_FROZEN[repo] = enc.requires_grad_(False).eval()
    return _DINO3_FROZEN[repo]


class Dino3UNet(nn.Module):
    """The decoder of DinoUNet on a DINOv3 vision transformer (patch 16).

    frozen=True keeps the encoder out of the module (no gradients, not in the state dict or the weight average),
    which is the only way the 6.7-billion-parameter ViT-7B fits; the checkpoint then holds the decoder only.
    """

    def __init__(self, repo, frozen=False, in_ch=3, fine=(32, 64), pyramid=(128, 256, 384, 512), blocks=2,
                 gates=True, dec_max=384, prior=0.027):
        super().__init__()
        enc = dino3_encoder(repo, frozen)
        self.frozen = frozen
        if frozen:
            self._enc = [enc]
        else:
            self.vit = enc
        dim, depth, self.patch = enc.config.hidden_size, enc.config.num_hidden_layers, enc.config.patch_size
        self.take = tuple(depth * (i + 1) // 4 for i in range(4))       # indices into hidden_states (0 = embeddings)
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(4)])
        self.proj = nn.ModuleList([nn.Conv2d(dim, c, 1) for c in pyramid])
        self.smooth = nn.ModuleList([ResBlock(c, c) for c in pyramid])
        self.fine0 = nn.Sequential(ResBlock(in_ch, fine[0]), ResBlock(fine[0], fine[0]))
        self.fine1 = nn.Sequential(ResBlock(fine[0], fine[1]), ResBlock(fine[1], fine[1]))
        enc_ch = [fine[0], fine[1], *pyramid]
        dec = [min(c, dec_max) for c in enc_ch[:-1]]
        below = dec[1:] + [enc_ch[-1]]
        order = range(len(dec) - 1, -1, -1)
        self.gates = nn.ModuleList([AttentionGate(enc_ch[i], below[i], max(enc_ch[i] // 2, 8)) for i in order]) if gates else None
        self.dec = nn.ModuleList([
            nn.Sequential(ResBlock(enc_ch[i] + below[i], dec[i]), *[ResBlock(dec[i], dec[i]) for _ in range(blocks - 1)])
            for i in order])
        self.out = nn.Conv2d(dec[0], 1, 1)
        nn.init.constant_(self.out.bias, math.log(prior / (1 - prior)))

    def tokens(self, rgb):
        if not self.frozen:
            return self.vit(pixel_values=rgb, output_hidden_states=True).hidden_states
        enc = self._enc[0]
        if next(enc.parameters()).device != rgb.device:
            enc.to(rgb.device)
        with torch.no_grad():
            return enc(pixel_values=rgb.half(), output_hidden_states=True).hidden_states

    def forward(self, x):
        b, _, h, w = x.shape
        f0 = self.fine0(x)
        skips = [f0, self.fine1(F.max_pool2d(f0, 2))]
        p = self.patch
        rgb = grey_as_rgb(x)
        if h % p or w % p:
            rgb = F.interpolate(rgb, size=(round(h / p) * p, round(w / p) * p), mode="bilinear", align_corners=False)
        gh, gw = rgb.shape[2] // p, rgb.shape[3] // p
        hidden = self.tokens(rgb)
        for i, k in enumerate(self.take):
            feat = self.norms[i](hidden[k][:, -gh * gw:].float()).transpose(1, 2).reshape(b, -1, gh, gw)
            feat = F.interpolate(self.proj[i](feat), size=(h // (4 << i), w // (4 << i)), mode="bilinear", align_corners=False)
            skips.append(self.smooth[i](feat))
        del hidden
        x = skips.pop()
        for j, dec in enumerate(self.dec):
            skip = skips[-j - 1]
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            if self.gates is not None:
                skip = self.gates[j](skip, x)
            x = dec(torch.cat((skip, x), dim=1))
        return self.out(x)


HIERA = {  # width, heads, blocks per stage, blocks with global attention, window per stage, position grid
    "hiera_t": (96, 1, (1, 2, 7, 2), (5, 7, 9), (8, 4, 14, 7), 7),
    "hiera_s": (96, 1, (1, 2, 11, 2), (7, 10, 13), (8, 4, 14, 7), 7),
    "hiera_b+": (112, 2, (2, 3, 16, 3), (12, 16, 20), (8, 4, 14, 7), 14),
    "hiera_l": (144, 2, (2, 6, 36, 4), (23, 33, 43), (8, 4, 16, 8), 7),
}


def to_windows(x, k):
    """(B,H,W,C) -> (B*windows,k,k,C), zero-padded at the bottom and right; also returns the padded size."""
    b, h, w, c = x.shape
    ph, pw = (-h) % k, (-w) % k
    if ph or pw:
        x = F.pad(x, (0, 0, 0, pw, 0, ph))
    hp, wp = h + ph, w + pw
    x = x.view(b, hp // k, k, wp // k, k, c).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(-1, k, k, c), (hp, wp)


def from_windows(x, k, padded, size):
    """Inverse of to_windows; size is the (H,W) to cut the padded map back to."""
    hp, wp = padded
    b = x.shape[0] // ((hp // k) * (wp // k))
    x = x.reshape(b, hp // k, wp // k, k, k, -1).permute(0, 1, 3, 2, 4, 5).reshape(b, hp, wp, -1)
    return x[:, :size[0], :size[1]]


def pool_tokens(x):
    """2x2 max pooling of a (B,H,W,C) token map."""
    return F.max_pool2d(x.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)


class HieraAttention(nn.Module):
    def __init__(self, dim, dim_out, heads, pool):
        super().__init__()
        self.heads, self.pool = heads, pool
        self.qkv = nn.Linear(dim, dim_out * 3)
        self.proj = nn.Linear(dim_out, dim_out)

    def forward(self, x):
        b, h, w, _ = x.shape
        q, k, v = self.qkv(x).reshape(b, h * w, 3, self.heads, -1).unbind(2)
        if self.pool:  # pooled queries: this is where the resolution halves between two stages
            q = pool_tokens(q.reshape(b, h, w, -1))
            h, w = q.shape[1:3]
            q = q.reshape(b, h * w, self.heads, -1)
        x = attend(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return self.proj(x.transpose(1, 2).reshape(b, h, w, -1))


class HieraMlp(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(dim, 4 * dim), nn.Linear(4 * dim, dim)])

    def forward(self, x):
        return self.layers[1](F.gelu(self.layers[0](x)))


class HieraBlock(nn.Module):
    """window: side of the attention windows in tokens (0 = the whole map). pool: halve the resolution."""

    def __init__(self, dim, dim_out, heads, window, pool, drop):
        super().__init__()
        self.window, self.pool, self.drop = window, pool, drop
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = HieraAttention(dim, dim_out, heads, pool)
        self.norm2 = nn.LayerNorm(dim_out, eps=1e-6)
        self.mlp = HieraMlp(dim_out)
        self.proj = nn.Linear(dim, dim_out) if dim != dim_out else None

    def path(self, y):
        if self.training and self.drop > 0:
            keep = torch.rand(y.shape[0], 1, 1, 1, device=y.device) >= self.drop
            y = y * keep.to(y.dtype) / (1 - self.drop)
        return y

    def forward(self, x):
        shortcut = x
        x = self.norm1(x)
        if self.proj is not None:
            shortcut = self.proj(x)
            if self.pool:
                shortcut = pool_tokens(shortcut)
        size, k = x.shape[1:3], self.window
        if k > 0:
            x, padded = to_windows(x, k)
        x = self.attn(x)
        if self.pool:  # the windows and the map are half as large now
            size, k = shortcut.shape[1:3], k // 2
            if k > 0:
                padded = (size[0] + (-size[0]) % k, size[1] + (-size[1]) % k)
        if k > 0:
            x = from_windows(x, k, padded, size)
        x = shortcut + self.path(x)
        return x + self.path(self.mlp(self.norm2(x)))


class HieraPatchEmbed(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, 7, stride=4, padding=3)


class Hiera(nn.Module):
    """Trunk of the SAM 2 image encoder (Hiera); parameter names match image_encoder.trunk.* of the released weights.

    Four stages at 1/4, 1/8, 1/16 and 1/32 resolution, the width doubling at each. Attention is windowed except
    in three blocks of the third stage. As in the original, the first block of a stage still uses the window of
    the stage before it. Input height and width must be multiples of 32.
    """

    def __init__(self, variant="hiera_b+", drop_path=0.0):
        super().__init__()
        dim, heads, stages, global_blocks, windows, grid = HIERA[variant]
        depth = sum(stages)
        self.ends = [sum(stages[:i + 1]) - 1 for i in range(len(stages))]
        self.dims = [dim * 2 ** i for i in range(len(stages))]
        self.patch_embed = HieraPatchEmbed(dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, dim, grid, grid))
        self.pos_embed_window = nn.Parameter(torch.zeros(1, dim, windows[0], windows[0]))
        self.checkpoint = False                             # training only: recompute block activations to save memory
        self.blocks = nn.ModuleList()
        stage = 0
        for i in range(depth):
            window = 0 if i in global_blocks else windows[stage]
            first = i - 1 in self.ends                      # first block of a new stage
            dim_out = dim * 2 if first else dim
            if first:
                heads, stage = heads * 2, stage + 1
            self.blocks.append(HieraBlock(dim, dim_out, heads, window, first, drop_path * i / max(1, depth - 1)))
            dim = dim_out

    def positions(self, h, w):
        pos = F.interpolate(self.pos_embed.float(), size=(h, w), mode="bicubic", align_corners=False)
        k = self.pos_embed_window.shape[-1]
        tiled = self.pos_embed_window.repeat(1, 1, -(-h // k), -(-w // k))[:, :, :h, :w]
        return (pos + tiled).permute(0, 2, 3, 1)

    def forward(self, x):
        """x: (B,3,H,W). Returns the four stage outputs, (B,C,H/4,W/4) .. (B,8C,H/32,W/32)."""
        x = self.patch_embed.proj(x).permute(0, 2, 3, 1)
        x = x + self.positions(x.shape[1], x.shape[2]).to(x.dtype)
        outs = []
        for i, block in enumerate(self.blocks):
            if self.checkpoint and self.training and i > 0:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
            if i in self.ends:
                outs.append(x.permute(0, 3, 1, 2))
        return outs


class Sam2UNet(nn.Module):
    """Attention U-Net decoder on the SAM 2.1 image encoder (Hiera trunk), with two extra full-resolution levels.

    Same layout as ConvNeXtUNet: the encoder starts at 1/4 resolution, so two residual levels trained from
    scratch supply the 1/1 and 1/2 skip features. The stage outputs of Hiera carry no final normalisation,
    so each gets a LayerNorm before it enters the decoder.
    """

    def __init__(self, variant="hiera_b+", in_ch=3, fine=(32, 64), blocks=2, gates=True, drop_path=0.1,
                 dec_max=384, prior=0.027):
        super().__init__()
        self.trunk = Hiera(variant, drop_path)
        dims = self.trunk.dims
        self.norms = nn.ModuleList([LayerNorm2d(c, eps=1e-6) for c in dims])
        self.fine0 = nn.Sequential(ResBlock(in_ch, fine[0]), ResBlock(fine[0], fine[0]))
        self.fine1 = nn.Sequential(ResBlock(fine[0], fine[1]), ResBlock(fine[1], fine[1]))
        enc = [fine[0], fine[1], *dims]
        dec = [min(c, dec_max) for c in enc[:-1]]
        below = dec[1:] + [enc[-1]]
        order = range(len(dec) - 1, -1, -1)
        self.gates = nn.ModuleList([AttentionGate(enc[i], below[i], max(enc[i] // 2, 8)) for i in order]) if gates else None
        self.dec = nn.ModuleList([
            nn.Sequential(ResBlock(enc[i] + below[i], dec[i]), *[ResBlock(dec[i], dec[i]) for _ in range(blocks - 1)])
            for i in order])
        self.out = nn.Conv2d(dec[0], 1, 1)
        nn.init.constant_(self.out.bias, math.log(prior / (1 - prior)))

    def forward(self, x):
        f0 = self.fine0(x)
        skips = [f0, self.fine1(F.max_pool2d(f0, 2))]
        rgb = grey_as_rgb(x)
        for norm, feat in zip(self.norms, self.trunk(rgb)):
            skips.append(norm(feat))
        x = skips.pop()
        for j, dec in enumerate(self.dec):
            skip = skips[-j - 1]
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            if self.gates is not None:
                skip = self.gates[j](skip, x)
            x = dec(torch.cat((skip, x), dim=1))
        return self.out(x)


def build(config):
    config = dict(config)
    arch = config.pop("arch")
    if arch == "resattunet":
        return ResAttUNet(**config)
    if arch == "convnext_unet":
        return ConvNeXtUNet(**config)
    if arch == "dino_unet":
        return DinoUNet(**config)
    if arch == "sam2_unet":
        return Sam2UNet(**config)
    if arch == "dino3_unet":
        return Dino3UNet(**config)
    raise ValueError("unknown arch: {}".format(arch))


def stride_of(config):
    if config["arch"] in ("convnext_unet", "dino_unet", "sam2_unet", "dino3_unet"):
        return 32
    return 2 ** (config.get("levels", 6) - 1)


def lloyd_codebook(values, levels, steps=40):
    """Ascending centroids of a 1-D k-means on values (run on a 8192-bin histogram): the set of `levels`
    numbers that represents the values with the smallest squared error."""
    lo, hi = float(values.min()), float(values.max())
    hist = torch.histc(values.float(), bins=8192, min=lo, max=hi)
    centre = lo + (torch.arange(8192, dtype=torch.float32) + 0.5) * (hi - lo) / 8192
    cdf = hist.cumsum(0) / hist.sum()
    book = torch.stack([centre[int((cdf >= (i + 0.5) / levels).nonzero()[0, 0])] for i in range(levels)])
    for _ in range(steps):
        assign = torch.bucketize(centre, (book[1:] + book[:-1]) / 2)
        weight = torch.zeros(levels).index_add_(0, assign, hist)
        total = torch.zeros(levels).index_add_(0, assign, hist * centre)
        book = torch.where(weight > 0, total / weight.clamp_min(1e-12), book).sort()[0]
    return book


def pack_state(state, bits=16, codes="uniform"):
    """Weights as stored in a submission file.

    bits=16: half precision. bits=8 or fewer: every tensor with more than one leading index and at least 4096
    values is stored as integer codes (2**bits levels, one byte each, so a zip compresses the smaller codes
    further) with its own range per leading index (output channel or row); the rest stays in half precision.
    codes="lloyd" instead divides each such tensor by its standard deviation per leading index and stores, per
    value, the index of the nearest entry of a codebook fitted to that tensor: about one bit better than
    equal steps for the same size.
    """
    levels = float(2 ** min(bits, 8) - 1)
    out = {}
    for k, v in state.items():
        if not v.is_floating_point():
            out[k] = v
        elif bits <= 8 and codes == "lloyd" and v.dim() >= 2 and v.shape[0] > 1 and v.numel() >= 4096:
            flat = v.float().flatten(1)
            scale = flat.std(dim=1).clamp_min(1e-12)
            flat = flat / scale[:, None]
            book = lloyd_codebook(flat.flatten(), int(levels) + 1)
            q = torch.bucketize(flat, (book[1:] + book[:-1]) / 2).to(torch.uint8)
            out[k] = {"q": q.reshape(v.shape), "scale": scale, "book": book}
        elif bits <= 8 and v.dim() >= 2 and v.shape[0] > 1 and v.numel() >= 4096:
            flat = v.float().flatten(1)
            lo, hi = flat.min(dim=1).values, flat.max(dim=1).values
            scale = (hi - lo).clamp_min(1e-12) / levels
            q = torch.round((flat - lo[:, None]) / scale[:, None]).clamp(0, levels).to(torch.uint8)
            out[k] = {"q": q.reshape(v.shape), "lo": lo, "scale": scale}
        else:
            # Half precision only where it is exact enough: batch-norm variances of a network trained far into
            # fitting exceed its range (65504) and would be stored as infinity.
            half = v.half()
            near = (half.float() - v.float()).abs() <= 1e-3 * v.float().abs().clamp_min(1e-4)
            out[k] = half if bool(torch.isfinite(half).all()) and bool(near.all()) else v.float()
    return out


def unpack_state(packed):
    """Inverse of pack_state: float32 tensors ready for load_state_dict."""
    out = {}
    for k, v in packed.items():
        if isinstance(v, dict) and "book" in v:
            shape = (-1,) + (1,) * (v["q"].dim() - 1)
            out[k] = v["book"].float()[v["q"].long()] * v["scale"].float().view(shape)
        elif isinstance(v, dict):
            shape = (-1,) + (1,) * (v["q"].dim() - 1)
            out[k] = v["q"].float() * v["scale"].float().view(shape) + v["lo"].float().view(shape)
        else:
            out[k] = v.float() if v.is_floating_point() else v
    return out
