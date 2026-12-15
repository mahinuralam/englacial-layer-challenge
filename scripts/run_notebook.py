#!/usr/bin/env python3
"""Execute the homework notebook from top to bottom and save the copy with outputs.

The kernel is started in Python's isolated mode (-I), like every other script of this project that reads the
downloaded files. --root is the folder the notebook works in (ENGLACIAL_ROOT): it downloads the data and the
starter kit there unless they are already present, and writes everything else below <root>/out.

--set NAME=VALUE replaces the assignment `NAME = ...` in the notebook's code before running (for a quick
test with few iterations); the notebook file itself is not changed.

  .venv/bin/python -I scripts/run_notebook.py --root runs/notebook/root --out notebooks/IS755_HW3_englacial_layers.ipynb
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

ROOT = Path(__file__).resolve().parent.parent
KERNEL = "englacial_isolated"


def install_kernel():
    """A kernel spec inside the project's environment that starts this Python with -I."""
    folder = Path(sys.prefix) / "share/jupyter/kernels" / KERNEL
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "kernel.json").write_text(json.dumps({
        "argv": [sys.executable, "-I", "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "Python 3 (isolated)", "language": "python"}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--notebook", default=str(ROOT / "notebooks/IS755_HW3_englacial_layers.ipynb"))
    ap.add_argument("--out", required=True, help="where to write the executed notebook")
    ap.add_argument("--root", required=True, help="working folder of the notebook (ENGLACIAL_ROOT)")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    a = ap.parse_args()

    install_kernel()
    nb = nbformat.read(a.notebook, as_version=4)
    for item in a.set:
        name, value = item.split("=", 1)
        pattern = re.compile(r"^{} = [^#\n]*".format(re.escape(name)), re.M)
        hits = [c for c in nb.cells if c.cell_type == "code" and pattern.search(c.source)]
        if len(hits) != 1:
            raise ValueError("{} is assigned in {} cells".format(name, len(hits)))
        hits[0].source = pattern.sub("{} = {}  ".format(name, value), hits[0].source, count=1)
    root = Path(a.root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    os.environ["ENGLACIAL_ROOT"] = str(root)
    os.environ["MPLBACKEND"] = "module://matplotlib_inline.backend_inline"
    client = NotebookClient(nb, timeout=None, kernel_name=KERNEL, resources={"metadata": {"path": str(root)}})
    t0, failed = time.time(), None
    try:
        client.execute()
    except CellExecutionError as err:
        failed = err
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, str(out))
    text = out.read_text()
    print("{} | {:.1f} min | {:.1f} MB | cells with output {} of {} | mentions of the home folder: {}".format(
        out, (time.time() - t0) / 60, out.stat().st_size / 1e6,
        sum(1 for c in nb.cells if c.cell_type == "code" and c.get("outputs")),
        sum(1 for c in nb.cells if c.cell_type == "code"), text.count(str(Path.home()))))
    if failed is not None:
        print(str(failed)[-6000:])
        sys.exit(1)


if __name__ == "__main__":
    main()
