# CS302 EchoNet-Dynamic

This repository is the course project on [EchoNet-Dynamic](https://github.com/echonet/dynamic) (Ouyang et al., 2020). The two branches below both start from `main` (`626acee`, “Fix setup.py and main.py bugs, configure environment”) and do not share later commits. Each branch keeps the official code under `dynamic/` and adds one experiment folder.

| Branch | Author | Task |
|---|---|---|
| [`RuoxiLiu_segmentation`](https://github.com/SolanaLiu0122/CS302_EchoNet/tree/RuoxiLiu_segmentation) | Ruoxi Liu | Left-ventricle segmentation |
| [`FionaChen623-patch-1`](https://github.com/SolanaLiu0122/CS302_EchoNet/tree/FionaChen623-patch-1) | Fiona Chen | Ejection-fraction prediction |

Videos and large checkpoints are not in either branch. EchoNet-Dynamic is obtained through the [Stanford AIMI access process](https://echonet.github.io/dynamic/#access). Component-level commands are in `segmentation/README.md` and `ef_prediction/README.md`.

Both tasks use the same apical four-chamber videos. Segmentation looks at two traced frames and draws the cavity. EF prediction looks at a short clip and estimates how much blood the ventricle pumps. The segmentation outline is what clinicians use to compute EF by hand; the two experiments study those two steps separately.

## Left-ventricle segmentation

Branch: `RuoxiLiu_segmentation`. Code and numbers are in `segmentation/`.

The network is the released DeepLabv3-ResNet50 (`deeplabv3_resnet50_random.pt`), with a one-channel output. Each video contributes two frames only: end-diastole (the larger cavity) and end-systole (the smaller cavity), both 112×112. The official decision rule is `logit > 0`. Dice and IoU below are pooled over frames, not the mean of per-video scores. The test split (1,276 videos, 2,552 frames) was used only after a choice had already been locked on the validation split (1,288 videos).

`dynamic/echonet/datasets/echo.py` replaces the removed `np.int` alias with `int`, so the dataset still loads on current NumPy. The architecture is otherwise unchanged.

### What was changed

1. **Error review, then a threshold sweep.** On the 20 worst validation videos, 14 cavities were painted too small, 4 were shifted relative to the human contour, and 2 were painted in the wrong place. Speckles outside the cavity were not the main error. The threshold was then chosen by pooled validation Dice among `logit > 0`, `−0.5`, `−1.0`, and `0.5`. **`logit > −0.5` won** (validation Dice 0.916508, versus 0.914167 at 0). The test set was scored only at 0 and at −0.5.
2. **BCE + Dice fine-tune.** Training continued from the official weights for 5 epochs at learning rate `1e-5`, with loss equal to pixel cross-entropy plus Dice. Checkpoints were selected by validation Dice. **Epoch 1 was best** (validation Dice 0.915108). Later epochs did not improve it. The same four thresholds were swept again on validation; **−0.5 was still best**. Test was scored only at 0 and at −0.5.
3. **Boundary-loss check.** One extra epoch added a boundary term at the same learning rate. Validation Dice stayed at 0.914978, the same as the starting weights, and the three inspected validation frames did not move. That checkpoint was **not** scored on the test set.
4. **Reliability pass.** The four already chosen test settings were scored again with per-video Dice, a count of videos below Dice 0.5, and mean HD95 contour distance.

Weight files (`best.pt`, `checkpoint.pt`) are about 300 MB each and are omitted. Figures, logs, and tables are under `segmentation/results/`.

### Test results

| Setting | Threshold | Pooled Dice | Pooled IoU | Dice ED | Dice ES |
|---|---:|---:|---:|---:|---:|
| Official weights | 0 | 0.915704 | 0.844514 | 0.902950 | 0.923655 |
| Official weights | −0.5 | 0.917911 | 0.848277 | 0.904015 | 0.926638 |
| BCE+Dice, epoch 1 | 0 | 0.916491 | 0.845854 | 0.903884 | 0.924390 |
| BCE+Dice, epoch 1 | −0.5 | **0.918176** | **0.848730** | 0.903764 | **0.927270** |

The threshold change on the official weights is **+0.002207** Dice and **+0.003763** IoU. Most of that gain is at end-systole (+0.002983 Dice). The fine-tune, compared with the official weights at the same threshold −0.5, adds **+0.000265** Dice. At threshold 0 the fine-tune adds +0.000787. End-diastole Dice is slightly lower after fine-tuning once the threshold is −0.5 (−0.000251).

| Setting | Threshold | Mean per-video Dice | Videos with Dice < 0.5 | Mean HD95 (pixels) |
|---|---:|---:|---:|---:|
| Official weights | 0 | 0.911980 | 0 | 3.2472 |
| Official weights | −0.5 | 0.914548 | 0 | 3.2261 |
| BCE+Dice, epoch 1 | 0 | 0.912800 | 0 | 3.2323 |
| BCE+Dice, epoch 1 | −0.5 | 0.914783 | 0 | 3.2170 |

No test video has a two-frame Dice below 0.5 under any of these four settings. Mean contour distance stays near 3.2 pixels and moves by at most 0.03 pixels. Lowering the threshold is the change that matches the dominant error (a cavity drawn too small). Five epochs of fine-tuning move the score by a much smaller amount, and the boundary loss did not.

## Ejection-fraction prediction

Branch: `FionaChen623-patch-1`. Code and aggregate tables are in `ef_prediction/`.

The starting model is the official R(2+1)D-18 EF checkpoint (`r2plus1d_18_32_2_pretrained.pt`), which reads a 32-frame clip. A residual temporal block is added on that backbone. At each of the 14×14 spatial sites, the block attends over a sequence of eight time tokens. MAE and RMSE are in ejection-fraction percentage points. Latency is median end-to-end time per clip. Per-video predictions and checkpoints stay local; the branch stores source and the small result tables.

### What was changed

1. **Temporal Transformer.** The block is added to the pretrained EchoNet CNN. The matched comparison updates `layer4` and the EF head in both models, with and without the block. A diagnostic then keeps that trained hybrid and either applies a diagonal mask at inference or blocks cross-time attention.
2. **Swin-based trials.** Three alternatives were scored against a matched EchoNet CNN: replacing the whole backbone with Video Swin-T, inserting a Swin-style block after the stem (before `layer1`), and inserting a Swin-style block after `layer3` (before `layer4`).
3. **Frame and clip budget.** The official pretrained weights are not retrained. One fixed clip window per video is sampled at 16, 20, 24, 26, 28, 30, and 32 frames. A second sweep varies how many clips are taken from each video (1, up to 3, up to 5, and dense sampling at a median of 8 clips), at both 24 and 32 frames per clip.

### Test and diagnostic results

Temporal block. Δ MAE is versus the pretrained EchoNet CNN.

| Model | Test MAE | Test RMSE | Δ MAE | Paired 95% CI | Parameters (M) | Median latency |
|---|---:|---:|---:|---|---:|---:|
| Pretrained EchoNet CNN | 4.352 | 5.516 | 0 | Reference | 31.301 | 46.67 ms |
| Fine-tuned CNN | 4.283 | 5.471 | −0.070 | [−0.228, +0.091] | 31.301 | 46.41 ms |
| CNN + Temporal Transformer | **4.21** | **5.37** | **−0.142** | **[−0.273, −0.012]** | 31.368 | 46.87 ms |
| Same hybrid, diagonal mask at inference | 4.203 | 5.365 | −0.149 | [−0.283, −0.016] | 31.368 | 46.86 ms |

Fine-tuning the CNN alone lowers MAE by 0.070 percentage points, and that interval includes zero. Adding the temporal block lowers MAE by **0.142** percentage points, and the paired interval excludes zero. The extra parameters are 0.067 M, and median latency stays within about 0.5 ms of the pretrained CNN. A diagonal mask on the same hybrid does not remove the gain (Δ MAE −0.149). Blocking cross-time attention in that trained model changes MAE by only **−0.007** percentage points.

Swin-based trials. All three were worse than, or level with, the matched EchoNet CNN.

| Variant | Change | Test MAE | Matched EchoNet MAE | Δ MAE |
|---|---|---:|---:|---:|
| Video Swin-T | Replace the entire CNN backbone | 8.209 | 4.577 | +3.632 |
| Swin-style block after the stem | Insert before `layer1` | 4.601 | 4.598 | +0.003 |
| Swin-style block after `layer3` | Insert before `layer4` | 4.604 | 4.598 | +0.006 |

Frame budget, official weights, one clip window per video. The operating point on the slides is **28 frames**: 4.378 percentage points at 41.2 ms, against 32 frames at 4.352 percentage points and 45.2 ms.

Clip count, 24 frames versus 32 frames:

| Clips per video | 24-frame MAE | 24-frame latency | 32-frame MAE | 32-frame latency |
|---|---:|---:|---:|---:|
| 1 | 4.543 | 37.8 ms | 4.352 | 45.6 ms |
| Up to 3 | **4.239** | 92.2 ms | **4.228** | 109.5 ms |
| Up to 5 | 4.305 | 128.5 ms | 4.306 | 158.2 ms |
| Dense sampling (median 8) | 4.337 | 187.9 ms | 4.306 | 232.1 ms |

Up to three clips gives the lowest observed MAE at both frame lengths. At that clip count, 24 frames instead of 32 cuts median latency by **15.8%**, and the observed MAE increase is **0.011** percentage points.

## How to read the two results together

- Segmentation’s useful change is the decision threshold (`logit > −0.5`), chosen because the official model under-fills the cavity. Fine-tuning the same network adds little, and a boundary loss adds nothing that was worth a test run.
- EF prediction’s useful change is the temporal block: **0.142** percentage points lower MAE than the pretrained CNN, with a paired interval that excludes zero, and almost no extra latency. The three Swin trials did not beat the EchoNet CNN. On speed, 28 frames stays close to the 32-frame MAE at a lower latency. Three clips is the clip count with the lowest MAE; there, 24 frames is 15.8% faster than 32, with an MAE increase of 0.011 percentage points.
- Reported segmentation Dice is on the full official test split (1,276 videos, 2,552 frames).
