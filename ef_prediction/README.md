# Efficient Ejection Fraction Prediction

CS302 Deep Learning for Computer Vision · Video-based EF regression

This component predicts left ventricular ejection fraction (EF) from one
fixed-window echocardiogram clip. It tests two changes to the official
EchoNet-Dynamic R(2+1)D-18 EF model.

1. **Temporal Transformer.** A residual temporal attention block between
   `layer3` and `layer4` processes eight time positions at each spatial
   location independently. The four-way ablation crosses the presence of
   the block with freezing or fine-tuning `layer4`. Every variant uses
   the same 32-frame input window.
2. **Frame budget.** The official pretrained model receives different
   numbers of frames sampled from the same window. Both the shorter clip
   and the 32-frame clip include the same window endpoints. The frame sweep
   measures which accuracy–latency combinations are available.

## Reported results

| Comparison | Split | Result |
|---|---|---|
| Temporal Transformer, both models fine-tune `layer4` | 32 + 64 disjoint TEST videos | Hybrid minus standard MAE: −0.073 percentage points. Paired, cohort-stratified 95% bootstrap interval: [−0.182, +0.034]. |
| Full vs. diagonal attention, equal parameter counts | 24 VAL videos, three seeds | Full attention has lower MAE in two of three seeds. The mean difference is −0.089 percentage points. |
| 24 vs. 32 frames, fixed pretrained model | 64 additional TEST videos | MAE: 4.894 vs. 4.577 percentage points. Median latency: 41.71 vs. 50.39 ms. P90: 43.88 vs. 53.55 ms. |

The Transformer comparison gives a small point estimate with uncertainty.
The validation bootstrap in the three-seed diagnostic resamples videos
conditional on those seeds. The 24-frame speedup comes from the fixed-model
frame experiment. Timing uses batch size one on the same CUDA session within
each comparison. End-to-end latency includes video decoding, preprocessing,
host-to-device transfer and EF inference.

The small aggregate tables in [results/](results/) are from the completed runs.
The archive contains source and aggregate metrics. Dataset files, checkpoints
and per-video predictions are kept in local working directories.

## Get the data and weights

1. Request individual access through the
   [Stanford AIMI Redivis dataset portal](https://stanford.redivis.com/datasets/66s1-2hsmzj5rn).
   See the [EchoNet-Dynamic access page](https://echonet.github.io/dynamic/#access)
   for the research use agreement. Use your authorized local copy for this project.
2. Download `r2plus1d_18_32_2_pretrained.pt` from the
   [authors' EF weights release](https://github.com/douyang/EchoNetDynamic/releases/tag/v1.0.0).
   The [direct checkpoint file](https://github.com/douyang/EchoNetDynamic/releases/download/v1.0.0/r2plus1d_18_32_2_pretrained.pt)
   is also available. This is the official EF checkpoint, with a local size
   of 250,572,083 bytes in the original project.

Place local inputs under this folder:

| Path relative to `ef_prediction/` | Contents |
|---|---|
| `data/redivis/EchoNet-Dynamic/FileList.csv` | Original, full label table with `FileName`, `Split` and `EF` |
| `data/redivis/EchoNet-Dynamic/Videos/` | Authorized AVI files, with original filenames |
| `checkpoints/r2plus1d_18_32_2_pretrained.pt` | Official EF weights |

If you already have the original project, you can reuse its EchoNet-Dynamic
directory and checkpoint. A directory symlink at the data path also works.
The other group component's segmentation inputs are separate.

## Set up and check the exact video list

Run commands from `ef_prediction/`. Use Python 3.9+ and a compatible
PyTorch/torchvision installation. On a GPU cluster, start in its CUDA-enabled
environment. For a new environment, install the requirements for the project.

```bash
python -m pip install -r requirements.txt
python dynamic/scripts/prepare_ef_data.py --list-only
```

The project uses **64 TRAIN, 24 VAL, 32 original TEST and 64 additional TEST**
videos. The script reconstructs the ordered selection with the original
seeds and checks it against the fingerprint from the recorded runs. It writes
`output/ef_data/used_video_paths.txt` and `output/ef_data/missing_video_paths.txt`
even if no AVI is available yet. Missing paths are relative to the data
directory. If your copy of the official table is reordered, use your local
copy of the supplied file list:

```bash
python dynamic/scripts/prepare_ef_data.py --list-only --video-list EF_Used_Videos_Local.csv
```

Once the requested AVIs are in place, omit `--list-only` from the same
command to calculate the normalization statistics from TRAIN.

## Reproduce the experiments

### Frame-budget results

```bash
python -u dynamic/scripts/sweep_ef_frame_budget.py --device cuda --split VAL
python -u dynamic/scripts/eval_ef_fresh_test.py --device cuda
```

The sweep uses 16, 20, 24, 26, 28, 30 and 32 frames. It produces a PNG
trade-off figure and accuracy–latency tables in `output/ef_frame_sweep_val/`.
The second command records the fixed 24/32 comparison on the additional 64
TEST videos in `output/ef_fresh_test/`, including median and P90 latency.
The smaller sweep and the 64-video comparison are reported separately.

### Temporal Transformer and mechanism checks

```bash
python -u dynamic/scripts/train_ef_hybrid.py --device cuda \
  --output-dir output/ef_hybrid_frozen_layer4

python -u dynamic/scripts/train_ef_hybrid.py --device cuda \
  --tune-layer4 --evaluate-original-test --output-dir output/ef_hybrid_gpu

python -u dynamic/scripts/eval_ef_hybrid_test.py --device cuda
python -u dynamic/scripts/train_ef_attention_depth.py --device cuda
python -u dynamic/scripts/verify_ef_attention.py analyze
python -u dynamic/scripts/verify_ef_attention.py train --device cuda
```

The first two commands train the paired models and select checkpoints by
validation MAE. The third uses those checkpoints on the additional TEST
subset. The depth experiment compares insertion after `layer2` and
`layer3`, and masks across-time attention during inference. The last two
commands produce the combined 96-video test comparison and the matched
training-time masking control. Each seed in the training control has the
same initialization, data order and fixed three-epoch schedule in both arms.

Most experiment scripts expect a new output directory. Use an alternative
output directory for isolated reruns. The verification command reads the
default output paths shown above. Runtime and small numerical differences
depend on the environment and GPU.

## References

- Ouyang et al. (2020), [Video-based AI for beat-to-beat assessment of cardiac function](https://doi.org/10.1038/s41586-020-2145-8).
  [Official EchoNet-Dynamic code](https://github.com/echonet/dynamic).
- Maani et al. (2024), [CoReEcho: Continuous Representation Learning for 2D+time Echocardiography Analysis](https://papers.miccai.org/miccai-2024/164-Paper2916.html).
