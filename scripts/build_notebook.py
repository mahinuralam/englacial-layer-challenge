#!/usr/bin/env python3
"""Assemble the homework notebook from notebooks/src/hw3_notebook.src and the project's own files.

The source file is a list of cells, each starting with a line `#%% md`, `#%% code` or
`#%% writefile <path in the notebook's output folder> <part>`. A writefile cell becomes a `%%writefile`
cell that holds project code, so the notebook is self-contained (it runs in Colab without this repository):

  seg_models.py parts A..E   src/seg_models.py reduced to the two architectures the submission uses
                             (the DINOv2 and SAM 2.1 encoders are left out), split into five cells
  make_submission            scripts/make_submission.py, unchanged

Placeholders in code cells: @@MANIFEST@@ (data/manifest.txt) and @@LABEL_SHIFT@@ (the non-zero entries of
splits/label_shifts_segment.json).

Before writing the notebook the reduced model file is checked against the full one: same parameter names
and counts for both networks, and identical outputs for identical weights.

--outputs-from takes a copy of the notebook that was executed (scripts/run_notebook.py) and puts its outputs
into the newly built one. This is for changing the text between the cells after a run: it is refused when
any code cell differs from the one that was executed. --run-root names the folder that run worked in: its
absolute path is cut out of printed output (torch.hub prints where it stores downloaded weights), so the
notebook shows paths relative to its own working folder.

  .venv/bin/python -I scripts/build_notebook.py
"""
import argparse
import importlib.util
import json
from pathlib import Path

import nbformat
import torch

ROOT = Path(__file__).resolve().parent.parent
UNET = {"arch": "resattunet", "base": 32, "levels": 6, "max_ch": 256, "blocks": 2, "gates": True, "tf_layers": 2}
CNX = {"arch": "convnext_unet", "variant": "tiny", "blocks": 2, "gates": True, "tf_layers": 0, "drop_path": 0.1,
       "dec_max": 384, "stages": 3}


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("expected exactly one occurrence of {!r}, found {}".format(old, text.count(old)))
    return text.replace(old, new)


def model_parts():
    """src/seg_models.py without the DINOv2 and SAM 2.1 encoders, as five pieces of text."""
    src = (ROOT / "src/seg_models.py").read_text()
    at = {name: src.index(name) for name in ("def pos2d(", "class ResAttUNet(", "class LayerNorm2d(",
                                             "class DinoAttention(", "def build(config):")}
    parts = {"A": src[:at["def pos2d("]], "B": src[at["def pos2d("]:at["class ResAttUNet("]],
             "C": src[at["class ResAttUNet("]:at["class LayerNorm2d("]],
             "D": src[at["class LayerNorm2d("]:at["class DinoAttention("]], "E": src[at["def build(config):"]:]}
    parts["A"] = replace_once(parts["A"], "from torch.utils.checkpoint import checkpoint\n", "")
    parts["E"] = replace_once(parts["E"], '    if arch == "dino_unet":\n        return DinoUNet(**config)\n'
                                          '    if arch == "sam2_unet":\n        return Sam2UNet(**config)\n', "")
    parts["E"] = replace_once(parts["E"], 'if config["arch"] in ("convnext_unet", "dino_unet", "sam2_unet"):',
                              'if config["arch"] == "convnext_unet":')
    return {k: v.strip("\n") + "\n" for k, v in parts.items()}


def check_reduced(parts):
    """The reduced file must define the same two networks as the full one."""
    spec = importlib.util.spec_from_file_location("seg_models_full", str(ROOT / "src/seg_models.py"))
    full = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(full)
    reduced = {}
    exec(compile("\n\n".join(parts[k] for k in "ABCDE"), "seg_models_reduced", "exec"), reduced)
    report = []
    for config in (UNET, CNX):
        torch.manual_seed(0)
        a = full.build(config).eval()
        b = reduced["build"](config).eval()
        if list(a.state_dict()) != list(b.state_dict()):
            raise ValueError("parameter names differ for {}".format(config["arch"]))
        b.load_state_dict(a.state_dict())
        raw = torch.randint(0, 256, (1, 64, 96), dtype=torch.uint8)
        with torch.no_grad():
            difference = float((a(full.prepare(raw)) - b(reduced["prepare"](raw))).abs().max())
        if difference != 0.0:
            raise ValueError("outputs differ for {}: {}".format(config["arch"], difference))
        packed = reduced["unpack_state"](reduced["pack_state"](a.state_dict(), 4))
        if any((packed[k] - v).abs().max() > 0 for k, v in full.unpack_state(full.pack_state(a.state_dict(), 4)).items()):
            raise ValueError("pack_state differs for {}".format(config["arch"]))
        report.append("{} {:,} parameters".format(config["arch"], sum(p.numel() for p in b.parameters())))
    return report


def label_shift_literal():
    shifts = json.loads((ROOT / "splits/label_shifts_segment.json").read_text())["label_shift"]
    items = ['"{}": {}'.format(k, int(v)) for k, v in sorted(shifts.items()) if int(v) != 0]
    lines = [", ".join(items[i:i + 3]) for i in range(0, len(items), 3)]
    return "{\n    " + ",\n    ".join(lines) + ",\n}", len(items)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=str(ROOT / "notebooks/src/hw3_notebook.src"))
    ap.add_argument("--out", default=str(ROOT / "notebooks/IS755_HW3_englacial_layers.ipynb"))
    ap.add_argument("--outputs-from", help="executed notebook whose outputs are copied into the new one")
    ap.add_argument("--run-root", default=str(ROOT / "runs/notebook/root"),
                    help="working folder of that run; its absolute path is removed from printed output")
    a = ap.parse_args()

    parts = model_parts()
    report = check_reduced(parts)
    embedded = dict(parts, make_submission=(ROOT / "scripts/make_submission.py").read_text().strip("\n") + "\n")
    manifest = (ROOT / "data/manifest.txt").read_text().strip()
    shift_text, n_shift = label_shift_literal()

    cells, kind, lines, first = [], None, [], set()

    def flush():
        if kind is None:
            return
        text = "\n".join(lines).strip("\n")
        if kind[0] == "md":
            if "@@" in text:
                raise ValueError("placeholder left in a text cell")
            cells.append(nbformat.v4.new_markdown_cell(text))
        elif kind[0] == "code":
            text = text.replace("@@MANIFEST@@", manifest).replace("@@LABEL_SHIFT@@", shift_text)
            if "@@" in text:
                raise ValueError("unknown placeholder in a code cell")
            cells.append(nbformat.v4.new_code_cell(text))
        else:
            _, path, part = kind
            # Appended parts start with blank lines, so the pieces stay separated whatever the magic does with
            # the last newline of a cell.
            head = "%%writefile {}\n".format(path) if path not in first else "%%writefile -a {}\n\n\n".format(path)
            first.add(path)
            cells.append(nbformat.v4.new_code_cell(head + embedded[part].rstrip("\n")))

    for line in Path(a.source).read_text().splitlines():
        if line.startswith("#%% "):
            flush()
            kind, lines = tuple(line[4:].split()), []
            if kind[0] not in ("md", "code", "writefile") or (kind[0] == "writefile" and len(kind) != 3):
                raise ValueError("bad cell header: " + line)
        else:
            lines.append(line)
    flush()

    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    nb.metadata["accelerator"] = "GPU"
    nb.metadata["colab"] = {"provenance": [], "gpuType": "T4"}
    if a.outputs_from:
        done = [c for c in nbformat.read(a.outputs_from, as_version=4).cells if c.cell_type == "code"]
        code = [c for c in nb.cells if c.cell_type == "code"]
        if len(done) != len(code) or any(d.source != c.source for d, c in zip(done, code)):
            raise ValueError("the code cells differ from the executed notebook: run it again instead")
        prefix, cut = str(Path(a.run_root).resolve()) + "/", 0
        for d, c in zip(done, code):
            c.outputs, c.execution_count = d.outputs, d.execution_count
            for o in c.outputs:
                if o.output_type == "stream" and prefix in o.text:
                    cut += o.text.count(prefix)
                    o.text = o.text.replace(prefix, "")
        left = nbformat.writes(nb).count(str(Path.home()))
        print("outputs copied from {} | run folder cut from printed paths {} time(s) | home folder still mentioned {} time(s)".format(
            Path(a.outputs_from).name, cut, left))
    nbformat.validate(nb)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, str(out))
    print("{} | {} cells ({} code) | reduced model file checked: {} | {} label shifts | {} manifest lines".format(
        out.relative_to(ROOT), len(cells), sum(c.cell_type == "code" for c in cells), "; ".join(report), n_shift,
        len(manifest.splitlines())))


if __name__ == "__main__":
    main()
