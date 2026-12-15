#!/usr/bin/env python3
"""Data scout for the iHARP englacial-layer challenge training set.

    python -I scripts/scout_data.py \
        --raw data/train/Raw-Images --masks data/train/Expert-Mask-Images \
        --out reports [--notes reports/visual_notes.md]

Writes <out>/data_scout.json, <out>/data_scout.md, <out>/per_image_stats.csv and
figures in <out>/figures/. Reads only; never writes into the data folders.

Sections (numbering follows the report):
 1 image format            5 raw intensity, entropy, SNR
 2 mask statistics         6 overlay figures (label completeness is judged by eye)
 3 label alignment         7 consecutive-frame boundaries
 4 metric sensitivity      8 grouped 80/20 split proposal
"""
import argparse
import csv
import json
import os
import re
import struct

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STEM_RE = re.compile(r"^Data_(\d{8})_(\d{2})_(\d{3})$")
OFFS = np.arange(-6, 7)          # rows around a label pixel for the alignment profile
TOP_OFFS = np.arange(-6, 8)      # rows around the TOP row of a 2-px label run (centre of the run = +0.5)
EIGHT = np.ones((3, 3), bool)    # 8-connectivity
OVERLAY_RGB = (255, 30, 30)


# ----------------------------------------------------------------------------- helpers
def png_header(path):
    with open(path, "rb") as f:
        b = f.read(33)
    w, h, depth, ctype = struct.unpack(">IIBB", b[16:26])
    names = {0: "grey", 2: "rgb", 3: "palette", 4: "grey+alpha", 6: "rgba"}
    return {"width": w, "height": h, "bit_depth": depth, "color_type": names.get(ctype, str(ctype))}


def load(path):
    im = Image.open(path)
    mode = im.mode
    arr = np.asarray(im if mode == "L" else im.convert("L"))
    return arr, mode


def q(x, ps=(0, 5, 25, 50, 75, 95, 100)):
    x = np.asarray(x, float)
    if x.size == 0:
        return {}
    out = {("p%d" % p): float(np.percentile(x, p)) for p in ps}
    out["mean"] = float(x.mean())
    return out


def metrics(pred, gt):
    tp = int(np.count_nonzero(pred & gt))
    fp = int(np.count_nonzero(pred & ~gt))
    fn = int(np.count_nonzero(~pred & gt))
    return {"iou": tp / max(tp + fp + fn, 1), "precision": tp / max(tp + fp, 1),
            "recall": tp / max(tp + fn, 1), "f1": 2 * tp / max(2 * tp + fp + fn, 1),
            "tp": tp, "fp": fp, "fn": fn}


def shift_rows(m, k):
    """Shift a mask k rows down (k < 0: up), filling with background."""
    out = np.zeros_like(m)
    if k == 0:
        out[:] = m
    elif k > 0:
        out[k:] = m[:-k]
    else:
        out[:k] = m[-k:]
    return out


def clipped_std(x):
    x = np.asarray(x, np.float32).ravel()
    mad = max(float(np.median(np.abs(x - np.median(x)))), 1.0)
    return float(x[np.abs(x - np.median(x)) <= 4 * 1.4826 * mad].std())


def vertical_runs(m):
    """Foreground runs along each column. Returns (col, start_row, end_row_exclusive), column-major."""
    h, w = m.shape
    p = np.zeros((h + 2, w), np.int8)
    p[1:-1] = m
    d = np.diff(p, axis=0)
    sc, sr = np.nonzero(d.T == 1)
    _, er = np.nonzero(d.T == -1)
    return sc, sr, er


def padding(raw):
    """Rows of pure-white (255) padding at the top and bottom of every column."""
    white = raw == 255
    h = raw.shape[0]
    top = np.where(white.all(0), h, np.argmin(white, axis=0))
    bot = np.where(white.all(0), h, np.argmin(white[::-1], axis=0))
    rows = np.arange(h)[:, None]
    valid = (rows >= top[None, :]) & (rows < (h - bot)[None, :])
    return top, bot, valid


def entropy_bits(values):
    hist = np.bincount(values.ravel(), minlength=256).astype(float)
    p = hist[hist > 0] / hist.sum()
    return float(-(p * np.log2(p)).sum())


def to_rgb(gray):
    return np.repeat(gray[:, :, None], 3, axis=2).copy()


def overlay(gray, mask, color=OVERLAY_RGB):
    rgb = to_rgb(gray)
    rgb[mask] = color
    return rgb


def side_by_side(a, b, gap=6):
    h = max(a.shape[0], b.shape[0])
    out = np.full((h, a.shape[1] + gap + b.shape[1], 3), 255, np.uint8)
    out[:a.shape[0], :a.shape[1]] = a
    out[:b.shape[0], a.shape[1] + gap:] = b
    return out


def upscale(rgb, k):
    return np.repeat(np.repeat(rgb, k, axis=0), k, axis=1)


# ----------------------------------------------------------------------------- per image
def analyse(stem, raw, mask_u8, acc):
    h, w = raw.shape
    m = mask_u8 > 127
    rec = {"stem": stem, "height": h, "width": w}
    date, seg, frame = STEM_RE.match(stem).groups()
    rec.update(date=date, segment=date + "_" + seg, frame=int(frame))

    # --- padding / rendering
    top, bot, valid = padding(raw)
    rec["top_pad_median"] = float(np.median(top))
    rec["top_pad_min"] = int(top.min())
    rec["top_pad_max"] = int(top.max())
    rec["bottom_pad_median"] = float(np.median(bot))
    rec["bottom_pad_min"] = int(bot.min())
    rec["bottom_pad_max"] = int(bot.max())
    rec["white_fraction"] = float((raw == 255).mean())
    rec["black_fraction"] = float((raw == 0).mean())
    rec["left_white_cols"] = int(np.argmin((raw == 255).all(0))) if not (raw == 255).all() else w
    rec["right_white_cols"] = int(np.argmin((raw == 255).all(0)[::-1])) if not (raw == 255).all() else w
    rec["label_px_in_padding"] = int(np.count_nonzero(m & ~valid))

    # --- mask statistics
    n_fg = int(m.sum())
    rec["fg_pixels"] = n_fg
    rec["fg_fraction"] = n_fg / m.size
    lab, n_comp = ndi.label(m, structure=EIGHT)
    rec["n_components"] = int(n_comp)
    objs = ndi.find_objects(lab)
    areas = np.bincount(lab.ravel(), minlength=n_comp + 1)[1:]
    widths = np.array([o[1].stop - o[1].start for o in objs], float)
    rec["n_components_lt10px"] = int((areas < 10).sum())
    acc["comp_width_frac"].append(widths / w)
    acc["comp_area"].append(areas)
    sc, sr, er = vertical_runs(m)
    run_len = er - sr
    acc["run_len"].append(run_len)
    per_col = np.bincount(sc, minlength=w)
    acc["runs_per_col"].append(per_col)
    rec["layers_per_col_median"] = float(np.median(per_col))
    rec["layers_per_col_max"] = int(per_col.max())
    rec["run_len_mean"] = float(run_len.mean()) if run_len.size else 0.0
    same = sc[1:] == sc[:-1]
    acc["gap_rows"].append((sr[1:] - er[:-1])[same])              # background rows between two layers
    acc["spacing_rows"].append((((sr[1:] + er[1:]) - (sr[:-1] + er[:-1])) / 2.0)[same])
    # slope over a 32-column baseline, per component
    rows_idx = np.arange(h)[:, None]
    for i, o in enumerate(objs):
        if widths[i] < 33:
            continue
        sub = lab[o] == i + 1
        centre = (sub * rows_idx[o[0]]).sum(0) / sub.sum(0)
        acc["slope32"].append(np.abs(centre[32:] - centre[:-32]) / 32.0)
    fr, fc = np.nonzero(m)
    acc["fg_row_counts"].append(np.bincount(fr, minlength=h))
    if n_fg:
        rec["first_label_row"] = int(fr.min())
        rec["last_label_row"] = int(fr.max())
        rec["first_label_minus_surface"] = float(fr.min() - np.median(top))
        rec["label_cols_fraction"] = float(m.any(0).mean())
        acc["label_depth_below_surface"].append(fr - top[fc])

    # --- label alignment: intensity profile across the label pixels
    for k, d in enumerate(OFFS):
        rr = fr + d
        ok = (rr >= 0) & (rr < h)
        acc["align_sum"][k] += raw[rr[ok], fc[ok]].astype(np.int64).sum()
        acc["align_cnt"][k] += int(ok.sum())
    inb = (fr + OFFS[0] >= 0) & (fr + OFFS[-1] < h)
    prof = raw[fr[inb][:, None] + OFFS[None, :], fc[inb][:, None]].astype(np.int16)
    for name, ext in (("argmin", prof.min(1, keepdims=True)), ("argmax", prof.max(1, keepdims=True))):
        dist = np.where(prof == ext, np.abs(OFFS)[None, :], 99)   # ties go to the offset nearest 0
        acc["align_" + name] += np.bincount(dist.argmin(1), minlength=len(OFFS))
    c5 = prof[:, 4:9]                                              # +-2 rows
    for name, ext in (("min5", c5.min(1, keepdims=True)), ("max5", c5.max(1, keepdims=True))):
        dist = np.where(c5 == ext, np.abs(OFFS[4:9])[None, :], 99)
        acc["align_" + name] += np.bincount(dist.argmin(1), minlength=5)

    # --- label-to-trough offset of this image: high-passed intensity around the top row of every 2-px run
    rawf = raw.astype(np.float32)
    hp15 = rawf - ndi.uniform_filter1d(rawf, 15, axis=0, mode="nearest")
    two = (run_len == 2) & (sr + TOP_OFFS[0] >= 0) & (sr + TOP_OFFS[-1] < h)
    rec["n_2px_runs"] = int(two.sum())
    rec["offset_reliable"] = False
    if two.sum() >= 200:
        p2 = hp15[sr[two][:, None] + TOP_OFFS[None, :], sc[two][:, None]]
        acc["top_prof_sum"] += p2.sum(0)
        acc["top_prof_cnt"] += int(two.sum())
        mp = p2.mean(0)
        acc["top_prof_per_image"].append(mp)
        k = int(mp.argmin())
        sub = 0.0
        if 0 < k < len(TOP_OFFS) - 1:
            den = mp[k - 1] - 2 * mp[k] + mp[k + 1]
            sub = float(0.5 * (mp[k - 1] - mp[k + 1]) / den) if den > 1e-6 else 0.0
        rec["trough_offset_rows"] = float(TOP_OFFS[k] + sub - 0.5)   # trough row minus label centre; + = trough deeper
        rec["trough_dip_grey"] = float(mp[k])
        rec["hp_grey_on_label"] = float(mp[6:8].mean())
        rec["offset_reliable"] = bool(mp[k] <= -1.0 and two.sum() >= 1000 and abs(rec["trough_offset_rows"]) <= 4.5)

    # --- metric sensitivity on the real labels
    variants = {}
    for k in (1, 2):
        p = np.zeros_like(m)
        p[k:] = m[:-k]
        variants["shift_down_%d" % k] = p
    p = np.zeros_like(m)
    p[:-1] = m[1:]
    variants["shift_up_1"] = p
    p = np.zeros_like(m)
    p[:, 1:] = m[:, :-1]
    variants["shift_right_1"] = p
    variants["dilate_vertical_1"] = ndi.binary_dilation(m, structure=np.ones((3, 1), bool))
    variants["dilate_3x3"] = ndi.binary_dilation(m, structure=EIGHT)
    variants["skeleton"] = skeletonize(m)
    rec["sens"] = {k: metrics(v, m) for k, v in variants.items()}
    rec["skeleton_pixels"] = int(variants["skeleton"].sum())

    # --- raw intensity
    acc["hist_all"] += np.bincount(raw.ravel(), minlength=256)
    acc["hist_valid"] += np.bincount(raw[valid], minlength=256)
    acc["hist_layer"] += np.bincount(raw[m & valid], minlength=256)
    acc["hist_bg"] += np.bincount(raw[~m & valid], minlength=256)
    acc["row_mean"].append(raw.mean(1))
    rec["mean"] = float(raw.mean())
    rec["std"] = float(raw.std())
    rec["mean_valid"] = float(raw[valid].mean())
    rec["std_valid"] = float(raw[valid].std())
    rec["entropy_bits"] = entropy_bits(raw)
    rec["entropy_bits_valid"] = entropy_bits(raw[valid])

    # SNR. Echo strength E = 255 - grey (the PNGs are inverted: strong echo = dark).
    echo = 255.0 - rawf
    last_valid = int(np.median(h - bot))                        # first padded row at the bottom
    lo, hi = max(last_valid - 260, 0), max(last_valid - 160, 1)  # flat noise floor, above the bottom fade
    band = echo[lo:hi]
    noise_mean = float(band.mean())
    noise_std = clipped_std(band - band.mean(1, keepdims=True))  # row means removed, 4-sigma clipped
    rec["last_valid_row"] = last_valid
    rec["noise_band_rows"] = [lo, hi]
    rec["noise_floor_mean_echo"] = noise_mean
    rec["noise_std_deep"] = noise_std
    if n_fg:
        r0, r1 = int(fr.min()), int(fr.max()) + 1
        rec["snr_layer_ratio"] = (float(echo[m].mean()) - noise_mean) / noise_std
        rec["snr_layer_db"] = float(20 * np.log10(max(rec["snr_layer_ratio"], 1e-6)))
        rec["snr_column_ratio"] = (float(echo[r0:r1].mean()) - noise_mean) / noise_std   # the labelled ice column
        rec["snr_column_db"] = float(20 * np.log10(max(rec["snr_column_ratio"], 1e-6)))
        # layer contrast against speckle: non-layer pixels within +-6 rows of a label, same columns
        near = ndi.binary_dilation(m, structure=np.ones((13, 1), bool)) & ~m & valid
        sigma = float(np.diff(rawf[r0:r1], axis=1).std() / np.sqrt(2))   # speckle: horizontal first difference
        rec["layer_contrast_grey"] = float(echo[m].mean() - echo[near].mean())
        rec["noise_sigma_hdiff"] = sigma
        rec["cnr_layer"] = rec["layer_contrast_grey"] / max(sigma, 1e-6)
        if "trough_dip_grey" in rec:
            rec["cnr_trough"] = -rec["trough_dip_grey"] / max(sigma, 1e-6)
    return rec, m, top, bot


# ----------------------------------------------------------------------------- consecutive frames
def highpass(img):
    f = img.astype(np.float32)
    return f - ndi.uniform_filter1d(f, 31, axis=0, mode="nearest")


def corr2(x, y):
    x = x - x.mean()
    y = y - y.mean()
    return float((x * y).sum() / (np.sqrt((x * x).sum() * (y * y).sum()) + 1e-9))


def register(hp_a, hp_b, max_shift=100, max_overlap=300, rows=(130, 800)):
    """Find the overlap ov (columns) and vertical shift s (rows) with  A[r, W-ov+i] ~ B[r-s, i].
    Returns (r, ov, s): r is the 2-D Pearson correlation of the high-passed strips."""
    h, w = hp_a.shape
    r0, r1 = rows
    best = (-2.0, 0)
    for sft in range(-max_shift, max_shift + 1):               # coarse: vertical shift at a few widths
        for ov in (48, 53, 60, 72, 90):
            r = corr2(hp_a[r0:r1, w - ov:], hp_b[r0 - sft:r1 - sft, :ov])
            if r > best[0]:
                best = (r, sft)
    s0 = best[1]
    best = (-2.0, 0, 0)
    for ov in range(4, max_overlap + 1):                        # fine: every width, shift +-3
        for sft in range(s0 - 3, s0 + 4):
            if r0 - sft < 0 or r1 - sft > h:
                continue
            r = corr2(hp_a[r0:r1, w - ov:], hp_b[r0 - sft:r1 - sft, :ov])
            if r > best[0]:
                best = (r, ov, sft)
    return best


def overlap_labels(mask_a, mask_b, ov, sft):
    """Agreement of the two frames' labels inside their shared columns (B moved onto A's rows)."""
    w = mask_a.shape[1]
    a = mask_a[:, w - ov:]
    b = shift_rows(mask_b[:, :ov], sft)
    v = np.ones((3, 1), bool)
    out = {"a_px": int(a.sum()), "b_px": int(b.sum()),
           "iou_exact": float((a & b).sum() / max((a | b).sum(), 1)),
           "a_within_1_row_of_b": float((a & ndi.binary_dilation(b, structure=v)).sum() / max(a.sum(), 1)),
           "b_within_1_row_of_a": float((b & ndi.binary_dilation(a, structure=v)).sum() / max(b.sum(), 1))}
    ca, sa, ea = vertical_runs(a)
    cb, sb, eb = vertical_runs(b)
    cen_a, cen_b = (sa + ea - 1) / 2.0, (sb + eb - 1) / 2.0
    diffs = []
    for c in range(ov):
        xa, xb = cen_a[ca == c], cen_b[cb == c]
        if len(xa) and len(xb):
            diffs.append(xb[np.abs(xa[:, None] - xb[None, :]).argmin(1)] - xa)   # nearest B layer for each A layer
    d = np.concatenate(diffs) if diffs else np.zeros(0)
    keep = np.abs(d) <= 4
    out.update(n_layer_crossings_a=int(len(cen_a)), matched_share=float(keep.mean()) if d.size else 0.0)
    if keep.any():
        out.update(mean_signed_row_diff=float(d[keep].mean()), median_abs_row_diff=float(np.median(np.abs(d[keep]))),
                   share_abs_le_half=float((np.abs(d[keep]) <= 0.5).mean()), share_abs_le_1=float((np.abs(d[keep]) <= 1).mean()))
    # layers in A's last column that continue in B (B column ov-1 is the same place)
    la, lb = cen_a[ca == ov - 1], cen_b[cb == ov - 1]
    out["layers_in_A_last_col"] = int(len(la))
    out["layers_in_B_same_col"] = int(len(lb))
    out["A_last_col_layers_found_in_B_within_1"] = int(sum(np.abs(lb - x).min() <= 1 for x in la)) if len(lb) else 0
    return out


CYAN = (0, 200, 255)


def consecutive(stems, raws, masks, tops, bots, fig_dir):
    info = {s: STEM_RE.match(s).groups() for s in stems}
    pairs = [(a, b) for a in stems for b in stems
             if info[a][:2] == info[b][:2] and int(info[b][2]) == int(info[a][2]) + 1]
    hp = {s: highpass(raws[s]) for s in set(x for p in pairs for x in p)}
    out = []
    for a, b in pairs:
        A, B = raws[a], raws[b]
        h, w = A.shape
        r, ov, sft = register(hp[a], hp[b])
        r_rev, ov_rev, s_rev = register(hp[b], hp[a])                    # wrong order, as a check
        rec = {"a": a, "b": b, "r2d": r, "overlap_cols": ov, "row_shift_b_to_a": sft,
               "reverse_order_r2d": r_rev, "found": bool(r >= 0.4)}
        fa, fb = A.astype(np.float32), B.astype(np.float32)
        rr = slice(130, 800)
        rb = slice(130 - sft, 800 - sft)
        rec["mad_literal_boundary"] = float(np.abs(fa[:, -1] - fb[:, 0]).mean())          # A last col vs B first col
        rec["mad_within_a_last_two_cols"] = float(np.abs(fa[:, -1] - fa[:, -2]).mean())
        rec["mad_registered_overlap"] = float(np.abs(fa[rr, w - ov:] - fb[rb, :ov]).mean())
        rec["exact_equal_share_registered"] = float((A[rr, w - ov:] == B[rb, :ov]).mean())
        rec["r_literal_boundary"] = corr2(hp[a][rr, -3:].mean(1), hp[b][rr, :3].mean(1))
        rec["r_within_a_adjacent"] = corr2(hp[a][rr, -6:-3].mean(1), hp[a][rr, -3:].mean(1))
        rec["top_pad_a_minus_b_in_overlap"] = float(np.median(tops[a][w - ov:]) - np.median(tops[b][:ov]))
        rec["labels"] = overlap_labels(masks[a], masks[b], ov, sft)
        out.append(rec)

        # figure 1: literal abutment (left) and registered mosaic (right), 320 columns either side
        n = 320
        yel = np.full((h, 3, 3), (255, 220, 0), np.uint8)
        lit = np.concatenate([overlay(A[:, -n:], masks[a][:, -n:]), yel, overlay(B[:, :n], masks[b][:, :n])], axis=1)
        b_img = np.full_like(B, 255)
        if sft >= 0:
            b_img[sft:] = B[:h - sft]
        else:
            b_img[:h + sft] = B[-sft:]
        reg = np.concatenate([overlay(A[:, -n:], masks[a][:, -n:]), yel,
                              overlay(b_img[:, ov:ov + n], shift_rows(masks[b], sft)[:, ov:ov + n], CYAN)], axis=1)
        Image.fromarray(side_by_side(lit, reg, gap=14)).save(os.path.join(fig_dir, "boundary_%s__%s.png" % (a, b[-3:])))
        # figure 2: the shared columns at 6x; A labels red, B labels cyan, both yellow
        am, bm = masks[a][:, w - ov:], shift_rows(masks[b][:, :ov], sft)
        rows_lab = np.nonzero((am | bm).any(1))[0]
        y0 = int(np.clip((np.median(rows_lab) if len(rows_lab) else h // 2) - 80, 0, h - 160))
        crop = A[y0:y0 + 160, w - ov:]
        lo_, hi_ = np.percentile(crop, [1, 99])
        crop = np.clip((crop.astype(np.float32) - lo_) / max(hi_ - lo_, 1) * 255, 0, 255).astype(np.uint8)
        both = to_rgb(crop)
        ca_, cb_ = am[y0:y0 + 160], bm[y0:y0 + 160]
        both[ca_ & ~cb_] = OVERLAY_RGB
        both[cb_ & ~ca_] = CYAN
        both[ca_ & cb_] = (255, 230, 0)
        Image.fromarray(side_by_side(upscale(to_rgb(crop), 6), upscale(both, 6), gap=12)).save(
            os.path.join(fig_dir, "boundary_overlap_zoom_%s__%s.png" % (a, b[-3:])))

    # null reference: the same registration between frames from different segments
    rng = np.random.default_rng(0)
    null = []
    while len(null) < 20:
        a, b = rng.choice(stems, 2, replace=False)
        if info[a][:2] != info[b][:2]:
            null.append(register(highpass(raws[a]), highpass(raws[b]))[0])
    return pairs, out, {"null_r2d_mean": float(np.mean(null)), "null_r2d_max": float(np.max(null))}


# ----------------------------------------------------------------------------- split
def propose_split(recs, pairs, n_val=14, seed=0, iters=40000):
    """Random search over whole flight segments for a validation set of exactly n_val frames whose
    label-density distribution matches the full set and that contains ~20% of the consecutive pairs."""
    groups = {}
    for r in recs:
        groups.setdefault(r["segment"], []).append(r["stem"])
    names = sorted(groups)
    fg = {r["stem"]: r["fg_fraction"] for r in recs}
    disp = {r["stem"]: bool(r.get("label_displaced", False)) for r in recs}
    disp_all = float(np.mean(list(disp.values())))
    date_of = {g: g.split("_")[0] for g in names}
    all_fg = np.sort([fg[s] for s in fg])
    qs = np.linspace(0.05, 0.95, 10)
    target_q = np.quantile(all_fg, qs)
    scale = all_fg.std()
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        chosen, n = [], 0
        for g in rng.permutation(names):
            if n + len(groups[g]) <= n_val:
                chosen.append(g)
                n += len(groups[g])
            if n == n_val:
                break
        if n != n_val:
            continue
        val = [s for g in chosen for s in groups[g]]
        vset = set(val)
        d_density = float(np.abs(np.quantile([fg[s] for s in val], qs) - target_q).mean() / scale)
        n_pairs = sum(1 for a, b in pairs if a in vset and b in vset)
        val_dates = {date_of[g] for g in chosen}
        straddle = sum(1 for g in names if g not in chosen and date_of[g] in val_dates)
        d_disp = abs(float(np.mean([disp[x] for x in val])) - disp_all)
        score = d_density + 0.1 * abs(n_pairs - 0.2 * len(pairs)) + 0.1 * straddle - 0.02 * len(chosen) + d_disp
        key = (round(score, 6), sorted(chosen))
        if best is None or key < best[0]:
            best = (key, sorted(chosen), sorted(val), d_density, n_pairs, straddle)
    _, chosen, val, d_density, n_pairs, straddle = best
    train = sorted(s for s in fg if s not in set(val))
    return {"method": "random search over whole flight segments (seed %d, %d draws); score = quantile distance of "
                      "label density + 0.1*|pairs_in_val - 20%% of pairs| + 0.1*(segments left in train that share "
                      "a date with validation) - 0.02*(validation segments) + |share of offset-label images in validation - overall share|" % (seed, iters),
            "n_segments_total": len(names), "val_segments": chosen, "val_stems": val, "train_stems": train,
            "n_val": len(val), "n_train": len(train), "n_val_segments": len(chosen),
            "n_train_segments": len(names) - len(chosen),
            "consecutive_pairs_in_val": n_pairs, "consecutive_pairs_in_train": len(pairs) - n_pairs,
            "train_segments_sharing_a_date_with_val": straddle,
            "val_fg_fraction": q([fg[s] for s in val]), "train_fg_fraction": q([fg[s] for s in train]),
            "density_quantile_distance_in_std": d_density,
            "offset_label_images_in_val": int(sum(disp[x] for x in val)),
            "offset_label_images_in_train": int(sum(disp[x] for x in train)),
            "segment_sizes": {g: len(groups[g]) for g in names}}


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--notes", default=None, help="optional markdown file with visual notes to append to the report")
    args = ap.parse_args()
    fig_dir = os.path.join(args.out, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    raw_stems = sorted(f[:-4] for f in os.listdir(args.raw) if f.lower().endswith(".png"))
    mask_stems = sorted(f[:-4] for f in os.listdir(args.masks) if f.lower().endswith(".png"))
    stems = [s for s in raw_stems if s in set(mask_stems)]
    assert stems and all(STEM_RE.match(s) for s in stems), "unexpected file names"

    acc = {k: [] for k in ("comp_width_frac", "comp_area", "run_len", "runs_per_col", "gap_rows", "spacing_rows",
                           "slope32", "fg_row_counts", "label_depth_below_surface", "row_mean", "top_prof_per_image")}
    acc.update(align_sum=np.zeros(len(OFFS), np.int64), align_cnt=np.zeros(len(OFFS), np.int64),
               align_argmin=np.zeros(len(OFFS), np.int64), align_argmax=np.zeros(len(OFFS), np.int64),
               align_min5=np.zeros(5, np.int64), align_max5=np.zeros(5, np.int64),
               top_prof_sum=np.zeros(len(TOP_OFFS)), top_prof_cnt=0,
               hist_all=np.zeros(256, np.int64), hist_valid=np.zeros(256, np.int64),
               hist_layer=np.zeros(256, np.int64), hist_bg=np.zeros(256, np.int64))
    recs, raws, masks, tops, bots = [], {}, {}, {}, {}
    fmt = {"raw_modes": {}, "mask_modes": {}, "raw_png": {}, "mask_png": {}, "sizes_hxw": {}, "size_mismatch": [],
           "mask_unique_values": set(), "masks_not_binary": []}
    for s in stems:
        rp, mp = os.path.join(args.raw, s + ".png"), os.path.join(args.masks, s + ".png")
        raw, rmode = load(rp)
        mk, mmode = load(mp)
        for key, val in (("raw_modes", rmode), ("mask_modes", mmode),
                         ("raw_png", "%(bit_depth)d-bit %(color_type)s" % png_header(rp)),
                         ("mask_png", "%(bit_depth)d-bit %(color_type)s" % png_header(mp)),
                         ("sizes_hxw", "%dx%d" % raw.shape)):
            fmt[key][val] = fmt[key].get(val, 0) + 1
        if raw.shape != mk.shape:
            fmt["size_mismatch"].append(s)
            continue
        u = set(int(v) for v in np.unique(mk))
        fmt["mask_unique_values"] |= u
        if not u <= {0, 255}:
            fmt["masks_not_binary"].append(s)
        rec, m, top, bot = analyse(s, raw, mk, acc)
        recs.append(rec)
        raws[s], masks[s], tops[s], bots[s] = raw, m, top, bot
    fmt["mask_unique_values"] = sorted(fmt["mask_unique_values"])
    stems = [r["stem"] for r in recs]
    same_shape = len(fmt["sizes_hxw"]) == 1
    H, W = recs[0]["height"], recs[0]["width"]

    # ---------------- aggregate
    cat = lambda k: np.concatenate(acc[k]) if acc[k] else np.zeros(0)
    run_len, per_col = cat("run_len"), cat("runs_per_col")
    widthf, area = cat("comp_width_frac"), cat("comp_area")
    fgf = np.array([r["fg_fraction"] for r in recs])
    thick_hist = {str(k): float((run_len == k).mean()) for k in range(1, 6)}
    thick_hist["6+"] = float((run_len >= 6).mean())
    order = np.argsort(widthf)
    cum = np.cumsum(area[order]) / area.sum()
    masks_out = {
        "unique_values": fmt["mask_unique_values"], "masks_not_strictly_0_255": fmt["masks_not_binary"],
        "fg_fraction": q(fgf), "fg_fraction_min_stem": stems[int(fgf.argmin())],
        "fg_fraction_max_stem": stems[int(fgf.argmax())],
        "fg_fraction_pooled": float(sum(r["fg_pixels"] for r in recs) / (len(recs) * H * W)),
        "components_per_image": q([r["n_components"] for r in recs]),
        "components_lt10px_total": int(sum(r["n_components_lt10px"] for r in recs)),
        "components_total": int(len(widthf)),
        "vertical_run_length": dict(q(run_len, (50, 95, 99, 100)), share_by_length=thick_hist, n_runs=int(run_len.size)),
        "layers_per_column": {"all_columns": q(per_col, (5, 50, 95, 100)),
                              "labelled_columns_only": q(per_col[per_col > 0], (5, 50, 95, 100)),
                              "per_image_median": q([r["layers_per_col_median"] for r in recs], (0, 50, 100)),
                              "per_image_max": q([r["layers_per_col_max"] for r in recs], (0, 50, 100))},
        "component_width_fraction": dict(q(widthf, (50, 75, 90, 99, 100)),
                                         share_ge_half_width=float((widthf >= 0.5).mean()),
                                         share_ge_90pct_width=float((widthf >= 0.9).mean()),
                                         pixel_weighted_median=float(widthf[order][np.searchsorted(cum, 0.5)])),
        "gap_between_layers_rows": q(cat("gap_rows"), (1, 5, 25, 50, 75)),
        "gap_share_le": {str(k): float((cat("gap_rows") <= k).mean()) for k in (1, 2, 3, 5)},
        "centre_spacing_rows": q(cat("spacing_rows"), (1, 5, 25, 50, 75)),
        "abs_slope_rows_per_col_32col_baseline": q(cat("slope32"), (50, 90, 99, 100)),
        "label_px_in_padding_total": int(sum(r["label_px_in_padding"] for r in recs)),
        "first_label_row": q([r["first_label_row"] for r in recs], (0, 50, 100)),
        "last_label_row": q([r["last_label_row"] for r in recs], (0, 50, 100)),
        "first_label_minus_surface_rows": q([r["first_label_minus_surface"] for r in recs], (0, 50, 100)),
        "label_depth_below_surface_rows": q(cat("label_depth_below_surface"), (1, 5, 25, 50, 75, 95, 99)),
        "labelled_column_fraction_per_image": q([r["label_cols_fraction"] for r in recs], (0, 50, 100)),
    }
    if same_shape:
        fg_rows = np.sum(acc["fg_row_counts"], axis=0)
        cdf = np.cumsum(fg_rows) / fg_rows.sum()
        masks_out["fg_row_quantiles"] = {"p%d" % p: int(np.searchsorted(cdf, p / 100)) for p in (1, 5, 25, 50, 75, 95, 99)}

    # alignment
    prof = acc["align_sum"] / np.maximum(acc["align_cnt"], 1)
    flank = np.r_[0:3, 10:13]
    trend = np.polyval(np.polyfit(OFFS[flank], prof[flank], 1), OFFS)
    det = prof - trend
    k_ext = int(np.abs(det).argmax())
    polarity = "dark trough (strong echo; the PNG grey scale is inverted)" if det[k_ext] < 0 else "bright ridge"
    half = det[k_ext] / 2
    inside = (det <= half) if det[k_ext] < 0 else (det >= half)
    align = {
        "offsets": OFFS.tolist(), "mean_grey": [round(float(v), 3) for v in prof],
        "detrended": [round(float(v), 3) for v in det],
        "extremum_offset_rows": int(OFFS[k_ext]), "extremum_depth_grey": float(det[k_ext]),
        "polarity": polarity, "rows_within_half_depth": int(inside.sum()),
        "depth_at_offset_pm1_relative": [float(det[k_ext - 1] / det[k_ext]) if k_ext > 0 else None,
                                         float(det[k_ext + 1] / det[k_ext]) if k_ext < len(OFFS) - 1 else None],
        "per_pixel_argmin_offset_share_pm6": {str(int(o)): float(v) for o, v in
                                              zip(OFFS, acc["align_argmin"] / max(acc["align_argmin"].sum(), 1))},
        "per_pixel_argmax_offset_share_pm6": {str(int(o)): float(v) for o, v in
                                              zip(OFFS, acc["align_argmax"] / max(acc["align_argmax"].sum(), 1))},
        "per_pixel_darkest_within_pm2_share": {str(int(o)): float(v) for o, v in
                                               zip(OFFS[4:9], acc["align_min5"] / max(acc["align_min5"].sum(), 1))},
        "per_pixel_brightest_within_pm2_share": {str(int(o)): float(v) for o, v in
                                                 zip(OFFS[4:9], acc["align_max5"] / max(acc["align_max5"].sum(), 1))},
        "n_label_pixels": int(acc["align_cnt"][6]),
    }

    # label-to-trough offset per image (2-px runs, high-passed intensity; see analyse)
    rel = [r for r in recs if r["offset_reliable"]]
    offs = np.array([r["trough_offset_rows"] for r in rel])
    typical = float(np.median(offs))
    for r in recs:
        r["offset_deviation_rows"] = int(np.rint(r["trough_offset_rows"] - typical)) if r["offset_reliable"] else None
        r["label_displaced"] = bool(r["offset_reliable"] and r["offset_deviation_rows"] != 0)
    devs = [r["offset_deviation_rows"] for r in rel]
    by_seg = {}
    for r in rel:
        by_seg.setdefault(r["segment"], []).append(r["trough_offset_rows"])
    multi = {k: v for k, v in by_seg.items() if len(v) >= 2}
    corr = lambda key: float(np.corrcoef(offs, [r[key] for r in rel])[0, 1])
    # what the offsets cost: a predictor that draws every labelled layer where a *typical* image has it
    sim = {}
    for bias in (0, 1, 2):            # prediction moved up by this many rows
        for extra in (0, 1, 2, 3):    # rows of extra thickness added on the upper side
            ms_ = []
            for r in recs:
                m = masks[r["stem"]]
                k = r["offset_deviation_rows"] or 0
                pred = np.zeros_like(m)
                for j in range(extra + 1):
                    pred |= shift_rows(m, k - bias - j)
                ms_.append(metrics(pred, m))
            sim["up%d_thicker%d" % (bias, extra)] = {x: float(np.mean([v[x] for v in ms_])) for x in ("iou", "precision", "recall", "f1")}
    align.update({
        "run_top_offsets": TOP_OFFS.tolist(),
        "run_top_profile_highpassed_grey": [round(float(v), 3) for v in acc["top_prof_sum"] / max(acc["top_prof_cnt"], 1)],
        "n_2px_runs": int(acc["top_prof_cnt"]),
        "per_image_offset": {
            "definition": "row of the intensity minimum (parabolic sub-pixel fit of the mean high-passed profile across "
                          "all 2-px label runs of the image) minus the row of the label centre; positive = the dark "
                          "layer line lies below the label. Reliable when the image has >= 1000 two-pixel runs and "
                          "the dip is at least 1 grey level and lies within 4.5 rows of the label (further away it may be a neighbouring layer).",
            "n_reliable": len(rel), "n_unreliable": len(recs) - len(rel),
            "unreliable_stems": [r["stem"] for r in recs if not r["offset_reliable"]],
            "typical_offset_rows(median)": typical, "offset_rows": q(offs, (0, 10, 25, 50, 75, 90, 100)),
            "std_rows": float(offs.std()),
            "deviation_histogram(rows from typical -> images)": {str(k): int(devs.count(k)) for k in sorted(set(devs))},
            "images_off_by_1_or_more": int(sum(k != 0 for k in devs)),
            "images_off_by_2_or_more": int(sum(abs(k) >= 2 for k in devs)),
            "stems_off_by_2_or_more": {r["stem"]: round(r["trough_offset_rows"], 2) for r in rel if abs(r["offset_deviation_rows"]) >= 2},
            "within_segment_std_rows": float(np.sqrt(np.mean([np.var(v) for v in multi.values()]))) if multi else None,
            "segments_with_2plus_reliable_frames": len(multi),
            "per_segment_offsets": {k: [round(x, 2) for x in v] for k, v in sorted(by_seg.items())},
            "corr_with_top_padding": corr("top_pad_median"), "corr_with_last_valid_row": corr("last_valid_row"),
            "corr_with_mean_grey": corr("mean_valid"), "corr_with_fg_fraction": corr("fg_fraction"),
        },
        "offset_cost_simulation": dict(sim, note="Prediction = the true mask moved to where a typical image has its "
                                       "labels relative to the dark line (per-image deviation rounded to whole rows, so sub-pixel "
                                       "differences are ignored; unreliable images assumed typical), then moved up by `up` rows and thickened "
                                       "upward by `thicker` rows. Mean over images. An oracle for layer choice: it "
                                       "knows exactly which layers are labelled."),
    })

    # metric sensitivity
    sens = {}
    for k in recs[0]["sens"]:
        tp, fp, fn = (sum(r["sens"][k][x] for r in recs) for x in ("tp", "fp", "fn"))
        sens[k] = {"mean_per_image": {x: float(np.mean([r["sens"][k][x] for r in recs]))
                                      for x in ("iou", "precision", "recall", "f1")},
                   "min_per_image_iou": float(np.min([r["sens"][k]["iou"] for r in recs])),
                   "max_per_image_iou": float(np.max([r["sens"][k]["iou"] for r in recs])),
                   "pooled": {"iou": tp / (tp + fp + fn), "precision": tp / (tp + fp), "recall": tp / (tp + fn),
                              "f1": 2 * tp / (2 * tp + fp + fn)}}

    # intensity
    hv = acc["hist_valid"].astype(float)
    hl, hb = acc["hist_layer"].astype(float), acc["hist_bg"].astype(float)
    g = np.arange(256)
    intensity = {
        "global_mean_all": float((acc["hist_all"] * g).sum() / acc["hist_all"].sum()),
        "global_mean_valid": float((hv * g).sum() / hv.sum()),
        "global_std_valid": float(np.sqrt((hv * g * g).sum() / hv.sum() - ((hv * g).sum() / hv.sum()) ** 2)),
        "layer_pixel_mean": float((hl * g).sum() / hl.sum()), "background_pixel_mean": float((hb * g).sum() / hb.sum()),
        "layer_pixel_std": float(np.sqrt((hl * g * g).sum() / hl.sum() - ((hl * g).sum() / hl.sum()) ** 2)),
        "background_pixel_std": float(np.sqrt((hb * g * g).sum() / hb.sum() - ((hb * g).sum() / hb.sum()) ** 2)),
        "white_255_fraction_all_pixels": float(acc["hist_all"][255] / acc["hist_all"].sum()),
        "black_0_fraction_all_pixels": float(acc["hist_all"][0] / acc["hist_all"].sum()),
        "per_image_mean": q([r["mean"] for r in recs]), "per_image_std": q([r["std"] for r in recs]),
        "per_image_mean_valid": q([r["mean_valid"] for r in recs]),
        "per_image_std_valid": q([r["std_valid"] for r in recs]),
        "entropy_bits": q([r["entropy_bits"] for r in recs]),
        "entropy_bits_valid": q([r["entropy_bits_valid"] for r in recs]),
        "snr_definitions": {
            "echo": "E = 255 - grey value (strong echo is dark in these PNGs)",
            "noise band": "rows [last_valid-260, last_valid-160) where last_valid is the first row of bottom white "
                          "padding: the flat noise floor below the deepest label (row 632) and above the bottom fade; "
                          "noise mean = mean E there, noise std = 4-sigma-clipped std of E there after removing each row's mean",
            "snr_layer": "(mean E over labelled layer pixels - noise mean) / noise std; dB = 20*log10(ratio)",
            "snr_column": "(mean E over all rows between the first and last labelled row - noise mean) / noise std",
            "cnr_layer": "(mean E on layer pixels - mean E on unlabelled pixels within +-6 rows of a label) / sigma, "
                         "sigma = std(horizontal first difference inside the labelled rows)/sqrt(2)  (speckle estimate)",
            "cnr_trough": "depth of the dip of the 15-row high-passed intensity at the dark line next to the labels / sigma"},
        "snr_layer_ratio": q([r["snr_layer_ratio"] for r in recs]), "snr_layer_db": q([r["snr_layer_db"] for r in recs]),
        "snr_column_ratio": q([r["snr_column_ratio"] for r in recs]),
        "snr_column_db": q([r["snr_column_db"] for r in recs]),
        "noise_std_deep": q([r["noise_std_deep"] for r in recs]),
        "noise_sigma_hdiff": q([r["noise_sigma_hdiff"] for r in recs]),
        "layer_contrast_grey": q([r["layer_contrast_grey"] for r in recs]),
        "cnr_layer": q([r["cnr_layer"] for r in recs]),
        "cnr_trough": q([r["cnr_trough"] for r in recs if "cnr_trough" in r]),
        "noise_floor_mean_grey": q([255 - r["noise_floor_mean_echo"] for r in recs]),
    }
    images = {
        "n_pairs": len(recs), "sizes_hxw": fmt["sizes_hxw"], "raw_pil_modes": fmt["raw_modes"],
        "mask_pil_modes": fmt["mask_modes"], "raw_png_format": fmt["raw_png"], "mask_png_format": fmt["mask_png"],
        "size_mismatch_pairs": fmt["size_mismatch"],
        "top_white_padding_rows_per_image_median": q([r["top_pad_median"] for r in recs], (0, 50, 100)),
        "top_white_padding_rows_min_max": [int(min(r["top_pad_min"] for r in recs)), int(max(r["top_pad_max"] for r in recs))],
        "bottom_white_padding_rows_per_image_median": q([r["bottom_pad_median"] for r in recs], (0, 50, 100)),
        "bottom_white_padding_rows_min_max": [int(min(r["bottom_pad_min"] for r in recs)),
                                              int(max(r["bottom_pad_max"] for r in recs))],
        "max_fully_white_left_cols": int(max(r["left_white_cols"] for r in recs)),
        "max_fully_white_right_cols": int(max(r["right_white_cols"] for r in recs)),
        "top_padding_jagged_images": int(sum(r["top_pad_max"] != r["top_pad_min"] for r in recs)),
    }

    # ---------------- consecutive frames and split
    pairs, cons, null = consecutive(stems, raws, masks, tops, bots, fig_dir) if same_shape else ([], [], {})
    split = propose_split(recs, pairs)

    # ---------------- figures
    # overlays for six images spanning label density
    order_fg = np.argsort(fgf)
    picks = [int(order_fg[int(round(t * (len(recs) - 1)))]) for t in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)]
    overlay_files = []
    for rank, i in enumerate(picks):
        s = stems[i]
        raw, m = raws[s], masks[s]
        name = "overlay_%d_%s.png" % (rank, s)
        Image.fromarray(side_by_side(to_rgb(raw), overlay(raw, m))).save(os.path.join(fig_dir, name))
        # zoom A: 4x around the label centroid; zoom B: 4x around the deepest labels
        fr, fc = np.nonzero(m)
        zooms = []
        for tag, (cy, cx) in (("a", (int(np.median(fr)), int(np.median(fc)))),
                              ("b", (int(np.percentile(fr, 99)) + 40, int(np.median(fc[fr >= np.percentile(fr, 90)]))))):
            y0 = int(np.clip(cy - 128, 0, H - 256))
            x0 = int(np.clip(cx - 176, 0, W - 352))
            crop_r, crop_m = raw[y0:y0 + 256, x0:x0 + 352], m[y0:y0 + 256, x0:x0 + 352]
            zname = "overlay_%d_%s_zoom_%s.png" % (rank, s, tag)
            Image.fromarray(side_by_side(upscale(to_rgb(crop_r), 4), upscale(overlay(crop_r, crop_m), 4), gap=12)).save(
                os.path.join(fig_dir, zname))
            zooms.append({"file": zname, "rows": [y0, y0 + 256], "cols": [x0, x0 + 352]})
        overlay_files.append({"stem": s, "fg_fraction": float(fgf[i]), "file": name, "zooms": zooms})

    # intensity histograms
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    ax[0].bar(g, acc["hist_all"] / acc["hist_all"].sum(), width=1.0, color="0.35")
    ax[0].set_yscale("log")
    ax[0].set(title="Grey-level histogram, all pixels of %d radargrams" % len(recs), xlabel="grey value", ylabel="share of pixels (log)")
    ax[1].plot(g, hb / hb.sum(), color="0.3", label="background (unlabelled, inside data area)")
    ax[1].plot(g, hl / hl.sum(), color="tab:red", label="labelled layer pixels")
    ax[1].set(title="Layer vs background grey levels", xlabel="grey value", ylabel="share of pixels")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "intensity_histogram.png"), dpi=130)
    plt.close(fig)

    if same_shape:
        rm = np.array(acc["row_mean"])
        fig, ax = plt.subplots(figsize=(8.5, 5))
        for row in rm:
            ax.plot(row, np.arange(H), color="0.75", lw=0.4)
        ax.plot(rm.mean(0), np.arange(H), color="k", lw=1.8, label="mean grey value per row (all images)")
        ax.set(xlabel="mean grey value (0 = black = strong echo)", ylabel="row (depth)", ylim=(H, 0),
               title="Depth profile of intensity and of labels")
        ax2 = ax.twiny()
        ax2.fill_betweenx(np.arange(H), 0, fg_rows / (len(recs) * W), color="tab:red", alpha=0.35)
        ax2.set_xlabel("labelled share of the row (red)", color="tab:red")
        ax.legend(loc="lower left")
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "depth_profile.png"), dpi=130)
        plt.close(fig)

    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    ax[0, 0].hist(fgf * 100, bins=20, color="tab:red")
    ax[0, 0].set(title="Foreground share per image", xlabel="% of pixels labelled", ylabel="images")
    ks = np.arange(1, 9)
    ax[0, 1].bar(ks, [(run_len == k).mean() if k < 8 else (run_len >= 8).mean() for k in ks], color="tab:blue")
    ax[0, 1].set(title="Line thickness (vertical run length per column)", xlabel="rows (8 = 8 or more)", ylabel="share of runs")
    ax[0, 2].hist(per_col, bins=np.arange(per_col.max() + 2) - 0.5, color="tab:green")
    ax[0, 2].set(title="Layers crossed per column", xlabel="labelled layers in the column", ylabel="columns")
    ax[1, 0].hist(widthf, bins=40, color="tab:purple")
    ax[1, 0].set(title="Component length / image width", xlabel="fraction of width", ylabel="components", yscale="log")
    ax[1, 1].hist([r["n_components"] for r in recs], bins=20, color="tab:orange")
    ax[1, 1].set(title="Connected components per image (8-conn.)", xlabel="components", ylabel="images")
    gaps = cat("gap_rows")
    ax[1, 2].hist(gaps[gaps <= 60], bins=np.arange(62) - 0.5, color="tab:brown")
    ax[1, 2].set(title="Background rows between neighbouring layers", xlabel="rows", ylabel="column crossings")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "mask_statistics.png"), dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(18, 4.4))
    ax[0].plot(OFFS, prof, "o-", color="k")
    ax[0].plot(OFFS, trend, "--", color="0.6", label="linear trend through the flanks")
    ax[0].axvline(0, color="tab:red", lw=0.8)
    ax[0].set(title="Mean grey value around all label pixels (n = %d)" % align["n_label_pixels"],
              xlabel="row offset from the label pixel (+ = deeper)", ylabel="mean grey value")
    ax[0].legend()
    for mp in acc["top_prof_per_image"]:
        ax[1].plot(TOP_OFFS - 0.5, mp, color="0.7", lw=0.5)
    ax[1].plot(TOP_OFFS - 0.5, align["run_top_profile_highpassed_grey"], "o-", color="k", label="all images pooled")
    ax[1].axvspan(-1, 1, color="tab:red", alpha=0.15, label="the 2-px label")
    ax[1].set(title="High-passed grey value across 2-px labels (one grey line per image)",
              xlabel="row offset from the label centre (+ = deeper)", ylabel="grey value minus 15-row mean")
    ax[1].legend()
    ax[2].hist(offs, bins=np.arange(-1.5, 5.01, 0.25), color="tab:blue")
    ax[2].axvline(typical, color="k", ls="--", label="median %.2f" % typical)
    ax[2].set(title="Per-image offset of the dark line from the label centre (%d reliable images)" % len(rel),
              xlabel="rows (+ = dark line below the label)", ylabel="images")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "label_alignment.png"), dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.2))
    names = list(sens)
    x = np.arange(len(names))
    for j, (mname, col) in enumerate((("iou", "k"), ("precision", "tab:blue"), ("recall", "tab:orange"), ("f1", "tab:green"))):
        ax.bar(x + (j - 1.5) * 0.2, [sens[n]["mean_per_image"][mname] for n in names], width=0.2, color=col, label=mname)
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("_", "\n") for n in names])
    ax.set(ylim=(0, 1.05), title="Score of the true mask after a tiny change (mean over images)")
    ax.legend(ncol=4)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "metric_sensitivity.png"), dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(1, 4, figsize=(17, 4))
    ax[0].scatter([r["mean_valid"] for r in recs], [r["std_valid"] for r in recs], c=fgf * 100, cmap="viridis")
    ax[0].set(title="Per-image mean vs std (data area)", xlabel="mean grey", ylabel="std grey")
    ax[1].hist([r["entropy_bits"] for r in recs], bins=20, color="0.3")
    ax[1].set(title="Shannon entropy per image", xlabel="bits per pixel", ylabel="images")
    ax[2].hist([r["snr_layer_db"] for r in recs], bins=20, color="tab:blue")
    ax[2].set(title="SNR of layer pixels over deep noise", xlabel="dB (20 log10)", ylabel="images")
    sc_ = ax[3].scatter([r["cnr_layer"] for r in recs], fgf * 100, c=[r["snr_layer_db"] for r in recs], cmap="plasma")
    ax[3].set(title="Layer contrast-to-noise vs label density", xlabel="CNR (layer contrast / speckle sigma)", ylabel="% labelled")
    fig.colorbar(sc_, ax=ax[3], label="SNR dB")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "per_image_statistics.png"), dpi=130)
    plt.close(fig)

    # ---------------- outputs
    for r in recs:
        r["sens_iou"] = {k: v["iou"] for k, v in r.pop("sens").items()}
    cols = [k for k in recs[0] if k not in ("sens_iou", "noise_band_rows")]
    with open(os.path.join(args.out, "per_image_stats.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(cols + ["iou_" + k for k in recs[0]["sens_iou"]])
        for r in recs:
            wr.writerow([r.get(k, "") for k in cols] + [round(v, 4) for v in r["sens_iou"].values()])

    result = {"images": images, "masks": masks_out, "label_alignment": align, "metric_sensitivity": sens,
              "intensity": intensity, "overlays": overlay_files,
              "consecutive_frames": {"pairs": [list(p) for p in pairs], "per_pair": cons, "null_reference": null},
              "split": split, "per_image": recs}
    with open(os.path.join(args.out, "data_scout.json"), "w") as f:
        json.dump(result, f, indent=1, default=float)
    write_markdown(result, args)
    print("pairs analysed: %d | figures in %s" % (len(recs), fig_dir))


def write_markdown(R, args):
    im, mk, al, se, it, sp = (R[k] for k in ("images", "masks", "label_alignment", "metric_sensitivity", "intensity", "split"))
    cf = R["consecutive_frames"]
    L = []
    A = L.append
    A("# Data scout: iHARP englacial-layer training set\n")
    A("Generated by `scripts/scout_data.py`. All numbers are in `data_scout.json`; per-image values in `per_image_stats.csv`.\n")
    A("## 1. Image format\n")
    A("- Pairs analysed: **%d**; sizes (H x W): %s" % (im["n_pairs"], im["sizes_hxw"]))
    A("- Radargram PIL mode %s, PNG %s. Mask PIL mode %s, PNG %s." % (im["raw_pil_modes"], im["raw_png_format"], im["mask_pil_modes"], im["mask_png_format"]))
    A("- Image/mask size mismatches: %s" % (im["size_mismatch_pairs"] or "none"))
    A("- White (255) padding rows at the top: per-image median %(p0).0f / %(p50).0f / %(p100).0f (min / median / max over images)" % im["top_white_padding_rows_per_image_median"]
      + "; per-column range %s. The top edge is stepped in %d images." % (im["top_white_padding_rows_min_max"], im["top_padding_jagged_images"]))
    A("- White padding rows at the bottom: per-image median %(p0).0f / %(p50).0f / %(p100).0f" % im["bottom_white_padding_rows_per_image_median"]
      + "; per-column range %s." % im["bottom_white_padding_rows_min_max"])
    A("- Fully white columns at the left / right edge (max over images): %d / %d." % (im["max_fully_white_left_cols"], im["max_fully_white_right_cols"]))
    A("- Share of all pixels that are exactly 255: %.2f%%; exactly 0: %.3f%%.\n" % (100 * it["white_255_fraction_all_pixels"], 100 * it["black_0_fraction_all_pixels"]))
    A("## 2. Masks\n")
    A("- Unique values over all masks: **%s**; masks with other values: %s" % (mk["unique_values"], mk["masks_not_strictly_0_255"] or "none"))
    f = mk["fg_fraction"]
    A("- Foreground share per image: min **%.3f%%** (%s), median **%.3f%%**, max **%.3f%%** (%s); pooled %.3f%%." % (
        100 * f["p0"], mk["fg_fraction_min_stem"], 100 * f["p50"], 100 * f["p100"], mk["fg_fraction_max_stem"], 100 * mk["fg_fraction_pooled"]))
    c = mk["components_per_image"]
    A("- Connected components per image (8-connectivity): min %.0f, median %.0f, max %.0f; %d of %d components are smaller than 10 px." % (
        c["p0"], c["p50"], c["p100"], mk["components_lt10px_total"], mk["components_total"]))
    v = mk["vertical_run_length"]
    A("- Line thickness (vertical run length per column, %d runs): mean %.2f, median %.0f, p95 %.0f, p99 %.0f, max %.0f rows. Share by length: %s." % (
        v["n_runs"], v["mean"], v["p50"], v["p95"], v["p99"], v["p100"],
        ", ".join("%s px %.1f%%" % (k, 100 * x) for k, x in v["share_by_length"].items())))
    lc = mk["layers_per_column"]
    A("- Layers crossed per column: median %.0f, p95 %.0f, max %.0f over all columns (labelled columns only: median %.0f). Per image the median ranges %.0f to %.0f and the maximum %.0f to %.0f." % (
        lc["all_columns"]["p50"], lc["all_columns"]["p95"], lc["all_columns"]["p100"], lc["labelled_columns_only"]["p50"],
        lc["per_image_median"]["p0"], lc["per_image_median"]["p100"], lc["per_image_max"]["p0"], lc["per_image_max"]["p100"]))
    w = mk["component_width_fraction"]
    A("- Horizontal extent of components as a fraction of image width: median %.3f, p90 %.3f, max %.3f; %.1f%% span at least half the width, %.1f%% at least 90%%. Half of all label pixels belong to components spanning at least %.2f of the width." % (
        w["p50"], w["p90"], w["p100"], 100 * w["share_ge_half_width"], 100 * w["share_ge_90pct_width"], w["pixel_weighted_median"]))
    gp = mk["gap_between_layers_rows"]
    A("- Background rows between vertically neighbouring layers: p1 %.0f, p5 %.0f, p25 %.0f, median %.0f; share of gaps <= 1 / 2 / 3 / 5 rows: %s." % (
        gp["p1"], gp["p5"], gp["p25"], gp["p50"], " / ".join("%.1f%%" % (100 * mk["gap_share_le"][k]) for k in ("1", "2", "3", "5"))))
    sl = mk["abs_slope_rows_per_col_32col_baseline"]
    A("- Layer slope (|rows per column| over 32 columns): median %.3f, p90 %.3f, p99 %.3f, max %.3f." % (sl["p50"], sl["p90"], sl["p99"], sl["p100"]))
    if "fg_row_quantiles" in mk:
        A("- Row (depth) distribution of label pixels: %s. First labelled row per image %.0f to %.0f (median %.0f); last labelled row %.0f to %.0f (median %.0f)." % (
            ", ".join("%s row %d" % kv for kv in mk["fg_row_quantiles"].items()),
            mk["first_label_row"]["p0"], mk["first_label_row"]["p100"], mk["first_label_row"]["p50"],
            mk["last_label_row"]["p0"], mk["last_label_row"]["p100"], mk["last_label_row"]["p50"]))
    d = mk["label_depth_below_surface_rows"]
    A("- Label depth below the top of the data (first non-white row of the column): p1 %.0f, p5 %.0f, median %.0f, p95 %.0f, p99 %.0f rows. First label of an image sits %.0f to %.0f rows below it (median %.0f)." % (
        d["p1"], d["p5"], d["p50"], d["p95"], d["p99"], mk["first_label_minus_surface_rows"]["p0"],
        mk["first_label_minus_surface_rows"]["p100"], mk["first_label_minus_surface_rows"]["p50"]))
    A("- Label pixels lying in white padding: %d. Share of columns with at least one label, per image: %.2f to %.2f (median %.2f).\n" % (
        mk["label_px_in_padding_total"], mk["labelled_column_fraction_per_image"]["p0"],
        mk["labelled_column_fraction_per_image"]["p100"], mk["labelled_column_fraction_per_image"]["p50"]))
    A("![mask statistics](figures/mask_statistics.png)\n")
    A("## 3. Label alignment\n")
    A("Mean grey value at row offsets -6..+6 from every label pixel (+ = deeper), %d label pixels:\n" % al["n_label_pixels"])
    A("| offset | " + " | ".join("%+d" % o for o in al["offsets"]) + " |")
    A("|---|" + "---|" * len(al["offsets"]))
    A("| mean grey | " + " | ".join("%.1f" % x for x in al["mean_grey"]) + " |")
    A("| detrended | " + " | ".join("%+.1f" % x for x in al["detrended"]) + " |\n")
    A("- Labels sit on a **%s**. The extremum of the profile is at offset **%+d rows**, %.1f grey levels from the local trend; %d row(s) lie within half of that depth; the rows at -1 / +1 of the extremum reach %s of it." % (
        al["polarity"], al["extremum_offset_rows"], al["extremum_depth_grey"], al["rows_within_half_depth"],
        " / ".join("%.0f%%" % (100 * x) if x is not None else "n/a" for x in al["depth_at_offset_pm1_relative"])))
    m5 = al["per_pixel_darkest_within_pm2_share"]
    A("- Per label pixel, the darkest pixel within +-2 rows sits at offset -2/-1/0/+1/+2 in %s of cases." % " / ".join("%.1f%%" % (100 * m5[k]) for k in ("-2", "-1", "0", "1", "2")))
    b5 = al["per_pixel_brightest_within_pm2_share"]
    A("- For comparison the brightest pixel within +-2 rows: %s.\n" % " / ".join("%.1f%%" % (100 * b5[k]) for k in ("-2", "-1", "0", "1", "2")))
    po = al["per_image_offset"]
    A("High-passed grey value (minus the 15-row mean) across the %d two-pixel label runs, by row offset from the run's top row (the label occupies offsets 0 and +1):\n" % al["n_2px_runs"])
    A("| offset | " + " | ".join("%+d" % o for o in al["run_top_offsets"]) + " |")
    A("|---|" + "---|" * len(al["run_top_offsets"]))
    A("| grey | " + " | ".join("%+.2f" % x for x in al["run_top_profile_highpassed_grey"]) + " |\n")
    A("**Per-image label offset.** %s\n" % po["definition"])
    o = po["offset_rows"]
    A("- %d of %d images give a reliable estimate. Offset in rows: min %.2f, p10 %.2f, p25 %.2f, **median %.2f**, p75 %.2f, p90 %.2f, max %.2f; std %.2f." % (
        po["n_reliable"], po["n_reliable"] + po["n_unreliable"], o["p0"], o["p10"], o["p25"], o["p50"], o["p75"], o["p90"], o["p100"], po["std_rows"]))
    A("- Deviation from the median, rounded to whole rows (rows -> images): %s. **%d images are off by 1 row or more, %d by 2 rows or more.**" % (
        ", ".join("%+d -> %d" % (int(k), v) for k, v in po["deviation_histogram(rows from typical -> images)"].items()),
        po["images_off_by_1_or_more"], po["images_off_by_2_or_more"]))
    A("- Images whose labels are 2 or more rows away from the typical position (offset in rows): %s." % (
        ", ".join("`%s` %+.1f" % (k[5:], v) for k, v in po["stems_off_by_2_or_more"].items()) or "none"))
    A("- Std of the offset between frames of the same flight segment: %.2f rows (over %d segments with 2+ reliable frames) against %.2f rows over all images. Correlation of the offset with top padding %.2f, with the last data row %.2f, with mean grey %.2f, with label density %.2f." % (
        po["within_segment_std_rows"], po["segments_with_2plus_reliable_frames"], po["std_rows"], po["corr_with_top_padding"],
        po["corr_with_last_valid_row"], po["corr_with_mean_grey"], po["corr_with_fg_fraction"]))
    A("- Per segment (reliable frames): %s." % "; ".join("%s: %s" % (k, ", ".join("%+.1f" % x for x in v)) for k, v in po["per_segment_offsets"].items()))
    A("- Not reliable (few labels or a weak dip): %s.\n" % (", ".join("`%s`" % x[5:] for x in po["unreliable_stems"]) or "none"))
    sim = al["offset_cost_simulation"]
    A("**What the offsets cost under exact-pixel scoring.** %s\n" % sim["note"])
    A("| prediction moved up by | +0 rows thicker | +1 | +2 | +3 |")
    A("|---|---|---|---|---|")
    for b in (0, 1, 2):
        A("| %d rows | " % b + " | ".join("IoU %.3f (P %.2f, R %.2f)" % (sim["up%d_thicker%d" % (b, e)]["iou"], sim["up%d_thicker%d" % (b, e)]["precision"], sim["up%d_thicker%d" % (b, e)]["recall"]) for e in range(4)) + " |")
    A("")
    A("![label alignment](figures/label_alignment.png)\n")
    A("## 4. Metric sensitivity on the real labels\n")
    A("The true mask is altered slightly and scored against itself (mean over the %d images; pooled-pixel IoU in the last column).\n" % im["n_pairs"])
    A("| prediction | IoU | Precision | Recall | F1 | pooled IoU |")
    A("|---|---|---|---|---|---|")
    for k, vv in se.items():
        m = vv["mean_per_image"]
        A("| %s | %.3f | %.3f | %.3f | %.3f | %.3f |" % (k.replace("_", " "), m["iou"], m["precision"], m["recall"], m["f1"], vv["pooled"]["iou"]))
    A("\n![metric sensitivity](figures/metric_sensitivity.png)\n")
    A("## 5. Raw intensity\n")
    A("- Global mean grey %.1f (all pixels), %.1f +- %.1f inside the data area. Labelled layer pixels: %.1f +- %.1f; unlabelled pixels: %.1f +- %.1f." % (
        it["global_mean_all"], it["global_mean_valid"], it["global_std_valid"], it["layer_pixel_mean"], it["layer_pixel_std"],
        it["background_pixel_mean"], it["background_pixel_std"]))
    A("- Per-image mean: %(p0).1f / %(p50).1f / %(p100).1f (min / median / max)" % it["per_image_mean"] + "; per-image std: %(p0).1f / %(p50).1f / %(p100).1f." % it["per_image_std"])
    A("- Shannon entropy of the 8-bit histogram: %(p0).2f / %(p50).2f / %(p100).2f bits per pixel (min / median / max)." % it["entropy_bits"])
    A("- SNR definitions:")
    for k, vv in it["snr_definitions"].items():
        A("  - `%s`: %s" % (k, vv))
    A("- SNR of layer pixels: %(p0).1f / %(p50).1f / %(p100).1f dB (min / median / max)" % it["snr_layer_db"] + "; as a ratio %(p0).1f / %(p50).1f / %(p100).1f." % it["snr_layer_ratio"])
    A("- SNR of the labelled ice column: %(p0).1f / %(p50).1f / %(p100).1f dB." % it["snr_column_db"])
    A("- Deep-band noise std: %(p0).2f / %(p50).2f / %(p100).2f grey levels" % it["noise_std_deep"] + "; speckle sigma from horizontal differences: %(p0).2f / %(p50).2f / %(p100).2f." % it["noise_sigma_hdiff"])
    A("- Layer contrast against its +-6-row neighbourhood: %(p0).1f / %(p50).1f / %(p100).1f grey levels" % it["layer_contrast_grey"] + "; contrast-to-noise ratio `cnr_layer`: %(p0).2f / %(p50).2f / %(p100).2f" % it["cnr_layer"] + "; measured at the dark line itself, `cnr_trough`: %(p0).2f / %(p50).2f / %(p100).2f." % it["cnr_trough"])
    A("- Noise floor grey level: %(p0).0f / %(p50).0f / %(p100).0f.\n" % it["noise_floor_mean_grey"])
    A("![intensity histogram](figures/intensity_histogram.png)\n")
    A("![depth profile](figures/depth_profile.png)\n")
    A("![per-image statistics](figures/per_image_statistics.png)\n")
    A("## 6. Overlay figures (label completeness)\n")
    A("Six images spanning the label-density range; each file shows the radargram alone and with the mask in red.\n")
    A("| stem | labelled % | full overlay | zooms (4x) |")
    A("|---|---|---|---|")
    for o in R["overlays"]:
        A("| %s | %.3f | [%s](figures/%s) | %s |" % (o["stem"], 100 * o["fg_fraction"], o["file"], o["file"],
                                                      ", ".join("[rows %d-%d, cols %d-%d](figures/%s)" % (z["rows"][0], z["rows"][1], z["cols"][0], z["cols"][1], z["file"]) for z in o["zooms"])))
    A("")
    A("## 7. Consecutive frames\n")
    A("%d consecutive pairs (same date and segment, frame numbers differing by 1). Each pair is registered by searching the overlap width (4 to 300 columns) and the vertical shift (+-100 rows) that maximise the 2-D correlation `r` of the high-passed strips: column `W-ov+i` of A against column `i` of B moved down by `shift` rows.\n" % len(cf["pairs"]))
    A("| A -> B | overlap cols | row shift | r | wrong-order r | top-padding difference | grey MAD: A last col vs B first col | within A, adjacent cols | registered overlap | label IoU in overlap (exact) | A labels within 1 row of B | B within 1 row of A | mean row diff B-A | share within 0.5 row | A's last-column layers / also in B |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for p in cf["per_pair"]:
        lb = p["labels"]
        A("| %s -> %s | %d | %+d | %.2f%s | %.2f | %+.0f | %.1f | %.1f | %.1f | %.3f | %.2f | %.2f | %s | %s | %d / %d |" % (
            p["a"][5:], p["b"][-3:], p["overlap_cols"], p["row_shift_b_to_a"], p["r2d"], "" if p["found"] else " (no match)",
            p["reverse_order_r2d"], p["top_pad_a_minus_b_in_overlap"], p["mad_literal_boundary"], p["mad_within_a_last_two_cols"],
            p["mad_registered_overlap"], lb["iou_exact"], lb["a_within_1_row_of_b"], lb["b_within_1_row_of_a"],
            ("%+.2f" % lb["mean_signed_row_diff"]) if "mean_signed_row_diff" in lb else "-",
            ("%.2f" % lb["share_abs_le_half"]) if "share_abs_le_half" in lb else "-",
            lb["layers_in_A_last_col"], lb["A_last_col_layers_found_in_B_within_1"]))
    ok = [p for p in cf["per_pair"] if p["found"]]
    if ok:
        A("\nOver the %d pairs with a match: overlap %d to %d columns (median %d); vertical shift %+d to %+d rows (median absolute %d); exact label IoU in the shared columns mean %.3f (min %.3f, max %.3f); share of label pixels within 1 row of the other frame's label: mean %.3f. Registration r for 20 unrelated frame pairs: mean %.2f, max %.2f.\n" % (
            len(ok), min(p["overlap_cols"] for p in ok), max(p["overlap_cols"] for p in ok), int(np.median([p["overlap_cols"] for p in ok])),
            min(p["row_shift_b_to_a"] for p in ok), max(p["row_shift_b_to_a"] for p in ok), int(np.median([abs(p["row_shift_b_to_a"]) for p in ok])),
            np.mean([p["labels"]["iou_exact"] for p in ok]), min(p["labels"]["iou_exact"] for p in ok), max(p["labels"]["iou_exact"] for p in ok),
            np.mean([(p["labels"]["a_within_1_row_of_b"] + p["labels"]["b_within_1_row_of_a"]) / 2 for p in ok]),
            cf["null_reference"]["null_r2d_mean"], cf["null_reference"]["null_r2d_max"]))
    A("Figures: `figures/boundary_<A>__<frame B>.png` (left: the two frames simply placed side by side at the yellow line; right: B moved by the registration, A labels red, B labels cyan) and `figures/boundary_overlap_zoom_<A>__<frame B>.png` (the shared columns at 6x; red = A only, cyan = B only, yellow = both).\n")
    A("## 8. Proposed 80/20 split by flight segment\n")
    A("- %d flight segments in total. Validation: **%d frames from %d segments**; training: **%d frames from %d segments**." % (
        sp["n_segments_total"], sp["n_val"], sp["n_val_segments"], sp["n_train"], sp["n_train_segments"]))
    A("- Consecutive pairs inside validation: %d; inside training: %d; none straddles the split. Training segments that share a calendar date with a validation segment: %d." % (
        sp["consecutive_pairs_in_val"], sp["consecutive_pairs_in_train"], sp["train_segments_sharing_a_date_with_val"]))
    A("- Labelled share, validation: min %.3f%% / median %.3f%% / max %.3f%% / mean %.3f%%; training: %.3f%% / %.3f%% / %.3f%% / %.3f%%." % (
        100 * sp["val_fg_fraction"]["p0"], 100 * sp["val_fg_fraction"]["p50"], 100 * sp["val_fg_fraction"]["p100"], 100 * sp["val_fg_fraction"]["mean"],
        100 * sp["train_fg_fraction"]["p0"], 100 * sp["train_fg_fraction"]["p50"], 100 * sp["train_fg_fraction"]["p100"], 100 * sp["train_fg_fraction"]["mean"]))
    A("- Images whose labels are off the typical position by 1 row or more: %d of %d in validation, %d of %d in training." % (
        sp["offset_label_images_in_val"], sp["n_val"], sp["offset_label_images_in_train"], sp["n_train"]))
    A("- Method: %s." % sp["method"])
    A("- Validation segments: %s" % ", ".join(sp["val_segments"]))
    A("- Validation stems:\n")
    for s in sp["val_stems"]:
        A("  - `%s`" % s)
    A("")
    if args.notes and os.path.isfile(args.notes):
        with open(args.notes) as f:
            L.append(f.read())
    with open(os.path.join(args.out, "data_scout.md"), "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
