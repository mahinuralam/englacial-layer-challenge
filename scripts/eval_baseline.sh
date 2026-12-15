#!/usr/bin/env bash
# Predict every radargram in data/train/Raw-Images with the starter kit's model.py, called exactly as the
# scoring server calls it, then score the validation list and the training list.
#   bash scripts/eval_baseline.sh runs/baseline_bce_dice
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN="$(cd "$1" && pwd)"
PY="$ROOT/.venv/bin/python"
cd "$ROOT"
"$PY" -I starter_kit/baseline_model.py --weights_dir "$RUN/weights" --images data/train/Raw-Images --output "$RUN/pred" | tail -2
for PART in val train; do
  echo "== $PART =="
  "$PY" -I scripts/score_predictions.py --pred "$RUN/pred" --masks data/train/Expert-Mask-Images \
      --list "splits/$PART.txt" --out "$RUN/${PART}_metrics" | tail -2
done
