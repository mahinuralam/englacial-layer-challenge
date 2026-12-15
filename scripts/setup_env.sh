#!/usr/bin/env bash
# Create .venv in the project root: PyTorch built for this machine's NVIDIA driver, plus the analysis packages.
#
#   bash scripts/setup_env.sh            # pick the CUDA build from nvidia-smi
#   bash scripts/setup_env.sh cu126      # or name the PyTorch wheel tag (cu132, cu130, cu126, cu118, cpu)
#   DRY_RUN=1 bash scripts/setup_env.sh  # only print what would be installed
#
# Nothing is written outside the project folder (pip cache is disabled).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python3}"
TAG="${1:-auto}"

if [ "$TAG" = auto ]; then
  read -r MAJ MIN < <(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA\( UMD\)\{0,1\} Version: \([0-9]*\)\.\([0-9]*\).*/\2 \3/p' | head -1) || true
  MAJ="${MAJ:-0}"; MIN="${MIN:-0}"
  if   [ "$MAJ" -gt 13 ] || { [ "$MAJ" -eq 13 ] && [ "$MIN" -ge 2 ]; }; then TAG=cu132
  elif [ "$MAJ" -eq 13 ]; then TAG=cu130
  elif [ "$MAJ" -eq 12 ] && [ "$MIN" -ge 6 ]; then TAG=cu126
  elif [ "$MAJ" -eq 12 ] || { [ "$MAJ" -eq 11 ] && [ "$MIN" -ge 8 ]; }; then TAG=cu118
  else TAG=cpu; fi
  echo "driver reports CUDA $MAJ.$MIN -> PyTorch wheel tag $TAG"
fi
echo "project: $ROOT | python: $($PY --version 2>&1) | torch index: https://download.pytorch.org/whl/$TAG"
[ "${DRY_RUN:-0}" = 1 ] && exit 0

if "$PY" -c "import ensurepip" 2>/dev/null; then
  "$PY" -m venv "$ROOT/.venv"
else
  # Ubuntu python without the python3-venv package: make the venv without pip, then have another
  # Python's pip (default: ~/miniconda3) install pip into it. Override with BOOTSTRAP_PIP=/path/to/python.
  "$PY" -m venv --without-pip "$ROOT/.venv"
  "${BOOTSTRAP_PIP:-$HOME/miniconda3/bin/python}" -m pip --python "$ROOT/.venv/bin/python" install --no-cache-dir pip
fi
"$ROOT/.venv/bin/python" -m pip install --no-cache-dir --upgrade pip
"$ROOT/.venv/bin/python" -m pip install --no-cache-dir torch torchvision --index-url "https://download.pytorch.org/whl/$TAG"
"$ROOT/.venv/bin/python" -m pip install --no-cache-dir numpy pillow scipy scikit-image opencv-python-headless matplotlib pandas tqdm
"$ROOT/.venv/bin/python" - <<'EOF'
import torch, torchvision
print("torch", torch.__version__, "| torchvision", torchvision.__version__, "| cuda available:", torch.cuda.is_available())
for i in range(torch.cuda.device_count()):
    print(" ", i, torch.cuda.get_device_name(i))
EOF
