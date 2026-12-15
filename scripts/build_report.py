#!/usr/bin/env python3
"""Build the homework report (HTML, then PDF with headless Chrome) from the notebook's results.

Every number in the report that the notebook computes is read from <run>/out/results.json, and the figures
are the ones the notebook saved, so the report cannot drift from the notebook. Text lives in
reports/report/report_template.html with {{name}} placeholders; this script fills them.

  .venv/bin/python -I scripts/build_report.py --run runs/notebook/root --author "First Last" --colab-link https://...

Optional files next to the template: leaderboard.png (the Codabench leaderboard screenshot).
"""
import argparse
import html
import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "reports/report"


def f(x, digits=3):
    return "{:.{}f}".format(x, digits)


def table(header, rows, cls="", bold_row=None):
    out = ['<table class="{}">'.format(cls), "<thead><tr>" + "".join("<th>{}</th>".format(h) for h in header) + "</tr></thead><tbody>"]
    for k, row in enumerate(rows):
        out.append('<tr class="{}">'.format("best" if k == bold_row else "") + "".join("<td>{}</td>".format(c) for c in row) + "</tr>")
    out.append("</tbody></table>")
    return "\n".join(out)


def pipeline_svg(unet_params, cnx_params, iters, zip_mb):
    """The submitted ensemble from radargram to mask, with the training recipe underneath."""
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 780 300" width="100%" font-family="sans-serif" font-size="10.5">',
             '<defs><marker id="a" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0,0 L7,3.5 L0,7 z" fill="#555"/></marker></defs>']

    def box(x, y, w, h, lines, fill, bold=True):
        parts.append('<rect x="{}" y="{}" width="{}" height="{}" rx="5" fill="{}" stroke="#333" stroke-width="0.8"/>'.format(x, y, w, h, fill))
        y0 = y + h / 2 - 6.5 * (len(lines) - 1) + 3.5
        for k, line in enumerate(lines):
            parts.append('<text x="{}" y="{}" text-anchor="middle"{}>{}</text>'.format(
                x + w / 2, y0 + 13 * k, ' font-weight="bold"' if bold and k == 0 else "", line))

    def arrow(x1, y1, x2, y2):
        parts.append('<line x1="{}" y1="{}" x2="{}" y2="{}" stroke="#555" marker-end="url(#a)"/>'.format(x1, y1, x2, y2))

    rows = [34, 98, 162]                                               # top of the three network boxes
    mid = rows[1] + 24
    box(6, mid - 24, 96, 48, ["Radargram", "1024 x 1408"], "#eeeeee")
    box(122, mid - 30, 112, 60, ["3 input channels", "grey value, data mask,", "depth below surface"], "#eeeeee")
    arrow(102, mid, 120, mid)
    nets = [("Residual attention U-Net, seed 0", "6 levels, transformer bottleneck, {} M".format(unet_params), "#dbe9f6"),
            ("Residual attention U-Net, seed 1", "same network, other random seed", "#dbe9f6"),
            ("Attention U-Net on ConvNeXt-Tiny", "ImageNet encoder, {} M".format(cnx_params), "#dff0d8")]
    for y, (title, sub, fill) in zip(rows, nets):
        box(268, y, 222, 48, [title, sub], fill)
        arrow(234, mid, 266, y + 24)
        arrow(490, y + 24, 520, mid)
    box(522, mid - 24, 92, 48, ["Mean of the 3", "probability maps"], "#fff3cd")
    box(634, mid - 24, 62, 48, ["Threshold", "0.25"], "#fff3cd")
    box(716, mid - 24, 58, 48, ["Layer", "mask"], "#f6dfe6")
    arrow(614, mid, 632, mid)
    arrow(696, mid, 714, mid)
    box(122, 232, 574, 34, ["Training of each network: all 70 frames, labels aligned per flight, full-height crops 1024 x 896, flips and",
                            "intensity jitter, cross-entropy + Dice, AdamW, {} iterations, averaged weights".format(iters)], "#ffffff", bold=False)
    parts.append('<line x1="379" y1="232" x2="379" y2="212" stroke="#555" stroke-dasharray="4 3" marker-end="url(#a)"/>')
    parts.append('<text x="122" y="285" fill="#444">Submitted package: the three networks in one {} MB zip (weights stored with 4 and 6 bits); '
                 'masks of two flights are moved 3 rows up.</text>'.format(zip_mb))
    parts.append("</svg>")
    return "\n".join(parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=str(ROOT / "runs/notebook/root"), help="the notebook's working folder")
    ap.add_argument("--lowmem-run", default=str(ROOT / "runs/notebook/smoke_root"),
                    help="working folder of the run with LOW_MEMORY=True (batch 2, twice the iterations)")
    ap.add_argument("--author", default="Md Mahinur Alam")
    ap.add_argument("--colab-link", default="https://colab.research.google.com/drive/14hWaLccK7E2Bh3rk986PeY8HyFJv8BPh?usp=sharing")
    ap.add_argument("--date", default="December 2026")
    ap.add_argument("--out", default=str(ROOT / "reports/IS755_Mahinur_HW3.pdf"))
    a = ap.parse_args()

    out_dir = Path(a.run) / "out"
    R = json.loads((out_dir / "results.json").read_text())
    (REPORT / "figures").mkdir(parents=True, exist_ok=True)
    for png in sorted((out_dir / "figures").glob("*.png")):
        shutil.copy2(png, REPORT / "figures" / png.name)

    E, V, B = R["eda"], R["validation"], R["baseline"]
    L = json.loads((Path(a.lowmem_run) / "out/results.json").read_text())
    low_gb = [run["peak_gb"] for run in L["training"].values()]
    low_iters = {run["history"][-1]["iter"] for run in L["training"].values()}
    if low_iters != {2 * run["history"][-1]["iter"] for run in R["training"].values()}:
        raise ValueError("--lowmem-run is not a run with twice the iterations of --run")
    base = B["val"]
    ens_key = "Ensemble of the three (threshold 0.25)"
    sub_key = "Ensemble as submitted (4/6/4-bit weights, no flip) (threshold 0.25)"
    ens, sub = V[ens_key], V[sub_key]
    singles = [V[k] for k in ("U-Net A (threshold 0.25)", "U-Net B (threshold 0.25)")]

    def med(k, d=2):
        return f(E[k]["median"], d)

    def rng(k, d=2):
        return "{} to {}".format(f(E[k]["min"], d), f(E[k]["max"], d))

    eda_rows = [
        ["Frame size", "{} x {} pixels, 8-bit grey; masks contain only 0 and 255".format(R["data"]["height"], R["data"]["width"])],
        ["Frames", "{} pairs from {} flight segments on {} days; {} pairs of consecutive frames".format(
            R["data"]["frames"], R["data"]["segments"], R["data"]["days"], R["data"]["consecutive_pairs"])],
        ["Labelled pixels per frame", "median {} %, range {} %".format(med("label_share_pct"), rng("label_share_pct", 3))],
        ["Line thickness", "{} % of vertical runs are 2 px, {} % are 3 px, {} % are 1 px".format(
            f(E["thickness_pct"][1], 0), f(E["thickness_pct"][2], 0), f(E["thickness_pct"][0], 0))],
        ["Labelled layers per column", "median {}, at most {}".format(f(E["layers_per_column_median"], 0), E["layers_per_column_max"])],
        ["Rows between neighbouring layers", "median {}; {} % of gaps are 2 rows or fewer".format(f(E["gap_median"], 0), f(E["gap_le2_pct"], 0))],
        ["Connected line pieces per frame", "median {}, range {}".format(med("components", 1), rng("components", 0))],
        ["Rows that carry labels", "{} to {} of {}".format(f(E["first_label_row"]["min"], 0), f(E["last_label_row"]["max"], 0), R["data"]["height"])],
        ["Mean grey of a frame (data pixels)", "median {}, range {}; standard deviation {}".format(med("mean_grey", 1), rng("mean_grey", 1), rng("std_grey", 1))],
        ["Mean grey: labelled / unlabelled pixels", "{} / {}".format(f(E["mean_grey_layer"], 1), f(E["mean_grey_background"], 1))],
        ["Image entropy (8-bit histogram)", "median {} bits, range {} (data pixels); {} with padding".format(
            med("entropy_bits"), rng("entropy_bits"), med("entropy_bits_with_padding"))],
        ["Estimated SNR of labelled layers", "median {} dB, range {} dB".format(med("snr_layer_db", 1), rng("snr_layer_db", 1))],
        ["Layer against its surroundings (CNR)", "median {} speckle standard deviations, range {}".format(med("cnr_layer"), rng("cnr_layer", 1))],
    ]
    eda_data_rows, eda_intensity_rows = eda_rows[:8], eda_rows[8:]

    def score_row(name, s):
        return [name, f(s["macro_iou"]), f(s["macro_p"]), f(s["macro_r"]), f(s["macro_f1"]), f(s["micro_iou"]),
                "{:+.3f}".format(s["macro_iou"] - base["macro_iou"]) if s is not base else ""]

    val_rows = [score_row("Starter baseline, threshold 0.5", base)]
    for name in ("U-Net A", "U-Net B", "ConvNeXt U-Net"):
        val_rows.append(score_row("{} alone".format(name), V[name + " (threshold 0.25)"]))
    val_rows.append(score_row("<b>Ensemble of the three</b>", ens))
    val_rows.append(score_row("Ensemble as packaged for the server", sub))

    T = R["tolerance"]
    tol_rows = []
    for label, key in (("exact pixel", "exact pixel"), ("within 1 row", "within 1 rows"), ("within 2 rows", "within 2 rows"),
                       ("within 5 rows", "within 5 rows")):
        b, o = T["Starter baseline | " + key], T["Our ensemble | " + key]
        tol_rows.append([label, f(b["precision"], 2), f(b["recall"], 2), f(o["precision"], 2), f(o["recall"], 2)])

    cv_rows = [[html.escape(r["question"]), html.escape(r["setting"]), f(r["macro IoU (out of fold)"], 4), html.escape(r["note"])]
               for r in R["cv"]]
    if R["cv"][-1]["question"] != "Reference":
        raise ValueError("the last row of the cross-validation table is expected to be the baseline reference")
    cv_rows[-1][3] += "; an earlier training run, {} in the notebook's run".format(f(base["macro_iou"]))

    def peak(name):
        return max(R["training"][name]["history"], key=lambda h: h["val_macro_iou"])["iter"]

    unet_peaks = sorted({peak("U-Net A"), peak("U-Net B")})
    train = R["training"]
    P = R.get("package", {})
    fit = P.get("train_fit", {})
    leaderboard = REPORT / "leaderboard.png"
    values = {
        "author": html.escape(a.author), "date": html.escape(a.date), "colab_link": ("<a href=\"{0}\">{0}</a>".format(html.escape(a.colab_link)) if a.colab_link.startswith("http") else html.escape(a.colab_link)),
        "eda_table": table(["Quantity", "Value"], eda_data_rows, "wide"),
        "eda_table_intensity": table(["Quantity", "Value"], eda_intensity_rows, "wide"),
        "offset_median": f(abs(E["offset_median"]), 2), "offset_side": "below" if E["offset_median"] > 0 else "above",
        "val_table": table(["Model", "IoU", "Precision", "Recall", "F1", "IoU, pixels pooled", "IoU gain"], val_rows, "num", bold_row=4),
        "tol_table": table(["Counted as correct", "Baseline precision", "Baseline recall", "Ensemble precision", "Ensemble recall"], tol_rows, "num"),
        "tol_ens_r0": f(T["Our ensemble | exact pixel"]["recall"], 2), "tol_ens_r1": f(T["Our ensemble | within 1 rows"]["recall"], 2),
        "cv_table": table(["Question", "Setting", "Macro IoU", "Note"], cv_rows, "cv"),
        "base_iou": f(base["macro_iou"]), "base_p": f(base["macro_p"]), "base_r": f(base["macro_r"]), "base_f1": f(base["macro_f1"]),
        "base_micro": f(base["micro_iou"]), "base_train_iou": f(B["train"]["macro_iou"]),
        "base_epoch": B["best_epoch"], "base_epochs": B["epochs_run"], "base_minutes": f(B["minutes"], 0),
        "ens_iou": f(ens["macro_iou"]), "ens_p": f(ens["macro_p"]), "ens_r": f(ens["macro_r"]), "ens_f1": f(ens["macro_f1"]),
        "ens_micro": f(ens["micro_iou"]), "ens_gain": "{:+.3f}".format(ens["macro_iou"] - base["macro_iou"]),
        "ens_rel": f(100 * (ens["macro_iou"] / base["macro_iou"] - 1), 0) if base["macro_iou"] > 0 else "n/a",
        "sub_iou": f(sub["macro_iou"]), "single_lo": f(min(s["macro_iou"] for s in singles)), "single_hi": f(max(s["macro_iou"] for s in singles)),
        "cnx_iou": f(V["ConvNeXt U-Net (threshold 0.25)"]["macro_iou"]),
        "unet_a_05": f(V["U-Net A (threshold 0.5)"]["macro_iou"]), "unet_a_025": f(V["U-Net A (threshold 0.25)"]["macro_iou"]),
        "frame_lo": f(min(ens["per_image_iou"]), 2), "frame_hi": f(max(ens["per_image_iou"]), 2),
        "cnr_le0": E["cnr_le0_frames"], "iters": sorted(low_iters)[0] // 2, "low_iters": sorted(low_iters)[0],
        "low_gb": "{} to {}".format(f(min(low_gb), 0), f(max(low_gb), 0)),
        "low_ens_iou": f(L["validation"][ens_key]["macro_iou"]),
        "cnx_peak_iter": peak("ConvNeXt U-Net"), "unet_peak_iter": " and ".join(str(p) for p in unet_peaks),
        "frames_better": R["validation_extra"]["frames_better"], "n_val": R["split"]["val"], "n_train": R["split"]["train"],
        "val_segments": R["split"]["val_segments"], "train_segments": R["split"]["train_segments"],
        "train_share": f(R["split"]["train_share_median"], 2), "val_share": f(R["split"]["val_share_median"], 2),
        "unet_params": "{:.1f}".format(R["models"]["resattunet"] / 1e6), "cnx_params": "{:.1f}".format(R["models"]["convnext_unet"] / 1e6),
        "unet_minutes": f(train["U-Net A"]["minutes"], 1), "cnx_minutes": f(train["ConvNeXt U-Net"]["minutes"], 1),
        "unet_gb": f(train["U-Net A"]["peak_gb"], 0), "cnx_gb": f(train["ConvNeXt U-Net"]["peak_gb"], 0),
        "zip_mb": f(P.get("zip_bytes", 0) / 1e6, 1), "fit_iou": f(fit.get("macro_iou", 0), 2), "fit_f1": f(fit.get("macro_f1", 0), 2),
        "total_minutes": f(R["minutes_total"], 0),
        "label_median": med("label_share_pct"), "label_max": f(E["label_share_pct"]["max"], 1),
        "snr_median": med("snr_layer_db", 0), "snr_lo": f(E["snr_layer_db"]["min"], 0), "snr_hi": f(E["snr_layer_db"]["max"], 0),
        "entropy_median": med("entropy_bits"), "entropy_lo": f(E["entropy_bits"]["min"], 2), "entropy_hi": f(E["entropy_bits"]["max"], 2),
        "cnr_median": med("cnr_layer", 1), "grey_layer": f(E["mean_grey_layer"], 0), "grey_bg": f(E["mean_grey_background"], 0),
        "iou_shift1": f(E["iou_shift_1_row"], 2), "iou_shift2": f(E["iou_shift_2_rows"], 2), "iou_thick": f(E["iou_thicker_by_1_row"], 2),
        "iou_col": f(E["iou_shift_1_column"], 2), "offset_std": f(E["offset_std"], 2), "offset_frames": E["offset_frames"],
        "offset_above": f(-E["trough_offset_rows"]["min"], 1), "offset_below": f(E["trough_offset_rows"]["max"], 1),
        "offset_ge1": E["offset_ge1_frames"], "thick2": f(E["thickness_pct"][1], 0), "layers_median": f(E["layers_per_column_median"], 0),
        "gap_median": f(E["gap_median"], 0), "background_pct": f(E["background_pct"], 0),
        "tol_base_p1": f(T["Starter baseline | within 1 rows"]["precision"], 2), "tol_ens_p1": f(T["Our ensemble | within 1 rows"]["precision"], 2),
        "tol_base_p0": f(T["Starter baseline | exact pixel"]["precision"], 2), "tol_ens_p0": f(T["Our ensemble | exact pixel"]["precision"], 2),
        "tol_ens_p5": f(T["Our ensemble | within 5 rows"]["precision"], 2), "tol_ens_r5": f(T["Our ensemble | within 5 rows"]["recall"], 2),
        "leaderboard": ('<img src="leaderboard.png" alt="Codabench leaderboard screenshot">' if leaderboard.exists() else
                        '<div class="placeholder">Leaderboard screenshot goes here (save it as reports/report/leaderboard.png and rebuild)</div>'),
    }
    values["pipeline_svg"] = pipeline_svg(values["unet_params"], values["cnx_params"], values["iters"], values["zip_mb"])
    text = (REPORT / "report_template.html").read_text()
    missing = sorted(set(re.findall(r"\{\{(\w+)\}\}", text)) - set(values))
    if missing:
        raise ValueError("the template uses unknown placeholders: {}".format(missing))
    text = re.sub(r"\{\{(\w+)\}\}", lambda m: str(values[m.group(1)]), text)
    (REPORT / "report.html").write_text(text)

    out = Path(a.out).resolve()
    profile = REPORT / ".chrome_profile"
    done = subprocess.run(["google-chrome", "--headless", "--disable-gpu", "--no-pdf-header-footer", "--user-data-dir=" + str(profile),
                           "--print-to-pdf=" + str(out), "file://" + str(REPORT / "report.html")], capture_output=True, text=True, timeout=180)
    shutil.rmtree(profile, ignore_errors=True)
    if not out.exists():
        raise RuntimeError("Chrome did not write the PDF: " + done.stderr[-500:])
    print("{} | {:.1f} MB | leaderboard screenshot: {} | author: {}".format(
        out.relative_to(ROOT), out.stat().st_size / 1e6, "included" if leaderboard.exists() else "PLACEHOLDER", a.author))


if __name__ == "__main__":
    main()
