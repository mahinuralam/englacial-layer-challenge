#!/usr/bin/env bash
# 5-fold grouped cross-validation of one training configuration.
#   bash scripts/run_cv.sh NAME [train_seg.py options ...]
# Trains runs/cv/NAME/fold0..4, predicts each fold's validation frames with the final weights
# (flip-averaged, probabilities saved), and scores the 70 out-of-fold masks.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAME="$1"; shift
PY="$ROOT/.venv/bin/python"
FOLDS="${FOLDS:-splits/cv5}"
OUT="$ROOT/runs/cv/$NAME"
mkdir -p "$OUT"
cd "$ROOT"
for k in 0 1 2 3 4; do
  if [ ! -f "$OUT/fold$k/last.pt" ]; then
    "$PY" -I scripts/train_seg.py --train-list "$FOLDS/fold${k}_train.txt" --val-list "$FOLDS/fold${k}_val.txt" \
        --out "$OUT/fold$k" "$@" > "$OUT/fold$k.log" 2>&1
    rm -f "$OUT/fold$k/best.pt"
  fi
  "$PY" -I scripts/predict_seg.py --ckpt "$OUT/fold$k/last.pt" --list "$FOLDS/fold${k}_val.txt" --out "$OUT/oof" --tta --save-prob > /dev/null
done
"$PY" -I scripts/score_predictions.py --pred "$OUT/oof" --masks data/train/Expert-Mask-Images --list $FOLDS/all.txt \
    --out "$OUT/oof_metrics" | tail -2 | tee "$OUT/result.txt"
