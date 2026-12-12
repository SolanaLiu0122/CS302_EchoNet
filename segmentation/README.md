# Left-ventricle segmentation

This branch is Ruoxi Liu's part of the project. It is based on `main` and sits beside `FionaChen623-patch-1`. The network stays the released DeepLabv3-ResNet50. The test set was not used to choose a threshold or a checkpoint.

Weight files are not included. `best.pt` and `checkpoint.pt` are about 300 MB each, above GitHub's 100 MB file limit. The videos are not included either.

`dynamic/echonet/datasets/echo.py` replaces removed `np.int` calls with `int`, so the dataset loads on current NumPy.

## What was tried

1. Validation error types, then a threshold sweep. Logit greater than −0.5 was selected. The test set was scored only at 0 and at −0.5.
2. Five epochs of cross-entropy plus Dice, learning rate 1e-5. Epoch 1 was kept. The threshold was chosen again on validation and was still −0.5.
3. One epoch of boundary loss at 1e-5. Three validation frames did not move, so that checkpoint was not scored on the test set.
4. The four already chosen test settings were scored again with per-video Dice, a failure count, and contour distance.

## Test set, 1,276 videos

| Setting | Threshold | Pooled Dice |
|---|---:|---:|
| Official weights | 0 | 0.915704 |
| Official weights | −0.5 | 0.917911 |
| Dice fine-tune, epoch 1 | −0.5 | 0.918176 |

The threshold change is +0.002207. The fine-tune adds +0.000265 at the same threshold −0.5. No test video has a two-frame Dice below 0.5. Mean contour distance stays near 3.2 pixels.

## Files

- `scripts/` — evaluation, fine-tuning, figure, and report scripts.
- `results/baseline/` — validation and test numbers, the 20 worst validation frames, and the threshold comparison figures.
- `results/dice_finetune/` — training log, validation threshold sweep, test table, and comparison figures. Checkpoints are omitted.
- `results/boundary_finetune/` — the one-epoch log and the three comparison figures. The test set was not run.
- `results/reliability/` — per-video Dice, failure rate, and HD95 for the four chosen test settings.
- `results/smoke/` — the first end-to-end check, not a reported score.
- `report/` — the short report and the full report.

The boundary comparison figures are in `results/boundary_finetune/compare/`. The script that drew them is not in this copy.
