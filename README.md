# Englacial layer annotation (IS 755, Homework 3)

Entry in the NSF HDR iHARP: Englacial Layer Annotation and Validation challenge (Codabench competition 18659): mark the pixels of
internal ice layers in 1024 x 1408 radar images. The submitted model is an ensemble of two residual attention
U-Nets and one attention U-Net on a ConvNeXt-Tiny encoder.

| | Macro IoU |
|---|---|
| Starter baseline, 80/20 split | 0.150 |
| Submitted ensemble, 80/20 split | 0.188 |
| Submitted ensemble, 5-fold cross-validation by flight | 0.190 |

Codabench score (F1, Development phase): 0.44, baseline 0.28.

Competition: https://www.codabench.org/competitions/18659/#/phases-tab

## Layout

```
src/seg_models.py        all network definitions
scripts/                 the pipeline (below)
scripts/experiments/     one-off studies; not needed to reproduce the submission
splits/                  80/20 lists, 5 folds grouped by flight, label row shifts
notebooks/               the homework notebook (EDA, baseline, ensemble, Codabench package) and its source
```

Not in the repository: the data, pretrained weights, training output, model weights, submission packages and
the organisers' starter kit. Get the starter kit with

```bash
git clone https://github.com/iharp-institute/iHARP-AI-Advanced-Challenge starter_kit
```

## Pipeline

All commands run from the project folder with `.venv/bin/python -I`.

| Step | Script |
|---|---|
| Environment | `scripts/setup_env.sh` |
| Download the data | `scripts/download_data.py` |
| EDA numbers and figures | `scripts/scout_data.py` |
| Splits | `scripts/make_folds.py` |
| Label row shifts per flight | `scripts/make_label_shifts.py`, `scripts/make_segment_shifts.py` |
| Starter baseline | `scripts/train_baseline.py`, `scripts/eval_baseline.sh` |
| Train one network | `scripts/train_seg.py` |
| Predict and score | `scripts/predict_seg.py`, `scripts/score_predictions.py` |
| 5-fold cross-validation of one recipe | `scripts/run_cv.sh NAME [train_seg options]` |
| Compare cross-validation runs | `scripts/compare_cv_runs.py` |
| Build a Codabench package | `scripts/make_submission.py` |
| Notebook | `scripts/build_notebook.py`, `scripts/run_notebook.py` |

The recipe of one ensemble member:

```bash
bash scripts/run_cv.sh slim256_s0 --max-ch 256 --iters 800 --warmup 100 --eval-every 100 --label-shifts splits/label_shifts_segment.json --seed 0
```
