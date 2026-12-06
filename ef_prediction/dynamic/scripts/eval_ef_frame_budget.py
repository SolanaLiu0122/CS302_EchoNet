"""Compare two frame budgets on the same fixed window without retraining."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from ef_data import DATA_DIR, PROJECT_ROOT, load_model
from ef_data import CLIP_FRAMES, SEED, read_clip


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--split", choices=("VAL", "TEST", "both"), default="both")
    parser.add_argument("--reduced-frames", type=int, default=16,
                        help="Number of frames in the smaller budget.")
    parser.add_argument("--repeats", type=int, default=3,
                        help="Timed forward passes per video and frame count.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--reference-dir", type=Path,
                        default=PROJECT_ROOT / "output" / "ef_data")
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "output" / "ef_frame_budget")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive.")
    if not 2 <= args.reduced_frames < CLIP_FRAMES:
        parser.error(f"--reduced-frames must be between 2 and {CLIP_FRAMES - 1}.")
    return args


def frame_indices(count):
    # Select from the 32 original inputs, keeping both window endpoints.
    return np.rint(np.linspace(0, CLIP_FRAMES - 1, count)).astype(np.intp)


def make_clip(frames, indices, mean, std):
    result = np.zeros((len(indices), *frames.shape[1:]), dtype=np.float32)
    valid = indices < len(frames)
    result[valid] = (frames[indices[valid]] - mean) / std
    return result


def make_inputs(path, indices, mean, std, device):
    frames = read_clip(path)
    clip = make_clip(frames, indices, mean, std)
    return torch.from_numpy(clip).permute(3, 0, 1, 2).contiguous().unsqueeze(0).to(device)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def warmup(model, path, indices_by_count, mean, std, device):
    for indices in indices_by_count.values():
        inputs = make_inputs(path, indices, mean, std, device)
        for _ in range(8):
            model(inputs)
        synchronize(device)


@torch.inference_mode()
def measure_video(model, path, indices, mean, std, device, repeats):
    # The first timed pass measures decode, preprocessing, transfer and prediction.
    synchronize(device)
    start = perf_counter()
    inputs = make_inputs(path, indices, mean, std, device)
    prediction = model(inputs).item()
    synchronize(device)
    pipeline_ms = (perf_counter() - start) * 1000

    # Reuse the same GPU input for synchronized model-forward timing.
    model_times = []
    for _ in range(repeats):
        synchronize(device)
        start = perf_counter()
        model(inputs)
        synchronize(device)
        model_times.append((perf_counter() - start) * 1000)
    return prediction, float(np.median(model_times)), pipeline_ms


def get_splits(args):
    manifest = pd.read_csv(args.reference_dir / "selected_videos.csv")
    names = ("VAL", "TEST") if args.split == "both" else (args.split,)
    rows_by_split = {name: manifest.loc[manifest["Split"] == name].reset_index(drop=True)
                     for name in names}
    for name, rows in rows_by_split.items():
        if rows.empty:
            raise SystemExit(f"Reference selected_videos.csv has no {name} videos.")
    return rows_by_split


def summarize(records, frame_counts):
    full, reduced = frame_counts
    ef = records["EF"].to_numpy()
    errors = {n: np.abs(records[f"ef_{n}"].to_numpy() - ef) for n in frame_counts}
    delta = errors[reduced] - errors[full]
    rng = np.random.default_rng(SEED)
    sample = rng.integers(0, len(delta), size=(10000, len(delta)))
    low, high = np.quantile(delta[sample].mean(axis=1), (0.025, 0.975))
    return {
        "n": len(records),
        f"mae_{full}_pp": errors[full].mean(),
        f"mae_{reduced}_pp": errors[reduced].mean(),
        f"extra_mae_{reduced}_pp": delta.mean(),
        "extra_mae_ci_low_pp": low,
        "extra_mae_ci_high_pp": high,
        **{f"{mode}_{n}_median_ms": records[f"{mode}_{n}_ms"].median()
           for mode in ("model", "pipeline") for n in frame_counts},
    }


def main():
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Run inside your GPU JupyterLab session.")
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    splits = get_splits(args)
    video_dir = args.data_dir / "Videos"
    missing = [name for rows in splits.values() for name in rows["FileName"]
               if not (video_dir / name).is_file()]
    if missing:
        raise SystemExit(f"Missing {len(missing)} videos, including {missing[0]}.")
    with np.load(args.reference_dir / "normalization.npz") as stats:
        mean, std = stats["mean"], stats["std"]

    args.output_dir.mkdir(parents=True, exist_ok=False)
    model = load_model().eval().to(device)
    full, reduced = CLIP_FRAMES, args.reduced_frames
    frame_counts = (full, reduced)
    indices_by_count = {count: frame_indices(count) for count in frame_counts}
    first_video = next(iter(splits.values()))["FileName"].iloc[0]
    print(f"Device: {device}. Official EF checkpoint. Warming up both input sizes.",
          flush=True)
    warmup(model, video_dir / first_video, indices_by_count, mean, std, device)

    summaries = []
    for split, rows in splits.items():
        predictions = []
        print(f"{split}: comparing both sizes on {len(rows)} fixed windows.", flush=True)
        for i, row in enumerate(rows.itertuples(index=False)):
            record = {"FileName": row.FileName, "EF": row.EF}
            counts = frame_counts if i % 2 == 0 else frame_counts[::-1]
            for count in counts:
                prediction, model_ms, pipeline_ms = measure_video(
                    model, video_dir / row.FileName, indices_by_count[count],
                    mean, std, device, args.repeats
                )
                record.update({f"ef_{count}": prediction, f"model_{count}_ms": model_ms,
                               f"pipeline_{count}_ms": pipeline_ms})
            predictions.append(record)
        table = pd.DataFrame(predictions)
        table.to_csv(args.output_dir / f"{split.lower()}_predictions.csv", index=False)
        summary = summarize(table, frame_counts)
        summaries.append({"split": split, **summary})
        print(f"{split}: MAE {full}={summary[f'mae_{full}_pp']:.3f} pp, "
              f"{reduced}={summary[f'mae_{reduced}_pp']:.3f} pp, "
              f"extra MAE={summary[f'extra_mae_{reduced}_pp']:.3f} pp", flush=True)
        for mode in ("model", "pipeline"):
            larger = summary[f"{mode}_{full}_median_ms"]
            smaller = summary[f"{mode}_{reduced}_median_ms"]
            print(f"{split} median {mode} latency: {full}={larger:.2f} ms, "
                  f"{reduced}={smaller:.2f} ms", flush=True)
    pd.DataFrame(summaries).to_csv(args.output_dir / "metrics.csv", index=False)


if __name__ == "__main__":
    main()
