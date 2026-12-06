"""Sweep EF frame budgets and plot the measured accuracy/latency trade-off."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from eval_ef_frame_budget import (
    CLIP_FRAMES, DATA_DIR, PROJECT_ROOT, SEED, frame_indices, get_splits,
    load_model, measure_video, warmup,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, nargs="+", default=[16, 20, 24, 26, 28, 30, 32])
    parser.add_argument("--latency-budgets-ms", type=float, nargs="+",
                        default=[35, 40, 45, 50, 55, 60])
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--split", choices=("VAL", "TEST"), default="VAL")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--reference-dir", type=Path,
                        default=PROJECT_ROOT / "output" / "ef_data")
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "output" / "ef_frame_sweep_val")
    parser.add_argument("--plot-only", action="store_true",
                        help="Create the figure from existing metrics without using CUDA.")
    args = parser.parse_args()
    args.frames = sorted(set(args.frames))
    if not args.plot_only:
        if len(args.frames) < 2 or args.frames[0] < 2 or args.frames[-1] != CLIP_FRAMES:
            parser.error(f"Include {CLIP_FRAMES} and at least one smaller budget of 2 frames or more.")
        if args.repeats < 1 or not all(np.isfinite(b) and b > 0 for b in args.latency_budgets_ms):
            parser.error("Use positive repeat counts and finite, positive latency budgets.")
    return args


def add_pareto_flag(metrics):
    metrics = metrics.copy()
    latency = metrics["median_pipeline_ms"].to_numpy()
    mae = metrics["mae_pp"].to_numpy()
    metrics["pareto"] = [
        not np.any((latency <= x) & (mae <= y) & ((latency < x) | (mae < y)))
        for x, y in zip(latency, mae)
    ]
    return metrics


def select_by_latency(metrics, budgets_ms):
    ranked = metrics.sort_values(["mae_pp", "median_pipeline_ms", "frames"])
    records = []
    for budget in sorted(set(budgets_ms)):
        feasible = ranked.loc[ranked["median_pipeline_ms"] <= budget]
        if feasible.empty:
            records.append({"budget_ms": budget, "status": "infeasible",
                            "frames": None, "mae_pp": None, "median_pipeline_ms": None})
        else:
            best = feasible.iloc[0]
            records.append({"budget_ms": budget, "status": "feasible", "frames": best["frames"],
                            "mae_pp": best["mae_pp"],
                            "median_pipeline_ms": best["median_pipeline_ms"]})
    result = pd.DataFrame(records)
    result["frames"] = result["frames"].astype("Int64")
    return result


def summarize(raw):
    errors = raw.assign(abs_error=(raw["prediction"] - raw["EF"]).abs())
    paired = errors.pivot(index="FileName", columns="frames", values="abs_error")
    baseline = paired[CLIP_FRAMES].to_numpy()
    rng = np.random.default_rng(SEED)
    resamples = rng.integers(0, len(paired), size=(10000, len(paired)))
    summary = []
    for count, group in errors.groupby("frames", sort=True):
        delta = paired[count].to_numpy() - baseline
        lo, hi = np.quantile(delta[resamples].mean(axis=1), [0.025, 0.975])
        summary.append({
            "frames": count, "n": len(group), "mae_pp": group["abs_error"].mean(),
            "extra_mae_vs_32_pp": delta.mean(), "extra_mae_ci_low_pp": lo,
            "extra_mae_ci_high_pp": hi, "median_model_ms": group["model_ms"].median(),
            "median_pipeline_ms": group["pipeline_ms"].median(),
        })
    metrics = pd.DataFrame(summary)
    base_latency = metrics.loc[metrics["frames"] == CLIP_FRAMES, "median_pipeline_ms"].iloc[0]
    metrics["pipeline_time_saved_pct"] = 100 * (1 - metrics["median_pipeline_ms"] / base_latency)
    return add_pareto_flag(metrics)


def plot_tradeoff(metrics, output_dir, split):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("Matplotlib unavailable. CSVs are ready; rerun with --plot-only "
              "in an environment with matplotlib.", flush=True)
        return

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    metrics = metrics.sort_values("frames")
    left.plot(metrics["frames"], metrics["median_pipeline_ms"], "o-", color="#146b74")
    left.set(xlabel="Input frames", ylabel="Median end-to-end latency (ms)",
             xticks=metrics["frames"], title="Latency by frame budget")
    right.scatter(metrics["median_pipeline_ms"], metrics["mae_pp"],
                  s=42, color="#3a6689", zorder=3)
    pareto = metrics.loc[metrics["pareto"]].sort_values("median_pipeline_ms")
    right.plot(pareto["median_pipeline_ms"], pareto["mae_pp"],
               "o--", color="#a6472c", label="Pareto frontier", zorder=2)
    for i, row in enumerate(metrics.itertuples(index=False)):
        dy = (7, -12, 12)[i % 3]
        right.annotate(f"{row.frames}f", (row.median_pipeline_ms, row.mae_pp),
                       xytext=(5, dy), textcoords="offset points", fontsize=9)
    right.set(xlabel="Median end-to-end latency (ms)", ylabel="EF MAE (percentage points)",
              title="Accuracy–latency trade-off")
    right.legend(frameon=False)
    right.margins(x=.17, y=.18)
    for ax in (left, right):
        ax.grid(alpha=.23)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle(f"EchoNet-Dynamic {split} subset · {int(metrics['n'].iloc[0])} videos")
    fig.savefig(output_dir / "frame_tradeoff.png", dpi=230)
    plt.close(fig)


def main():
    args = parse_args()
    metrics_path = args.output_dir / "metrics.csv"
    if args.plot_only:
        metrics = pd.read_csv(metrics_path)
        plot_tradeoff(metrics, args.output_dir, str(metrics["split"].iloc[0]))
        return

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Open the GPU JupyterLab session.")
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    rows = get_splits(args)[args.split]
    video_dir = args.data_dir / "Videos"
    missing = [name for name in rows["FileName"] if not (video_dir / name).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} videos unavailable, including {missing[0]}.")
    with np.load(args.reference_dir / "normalization.npz") as stats:
        mean, std = stats["mean"], stats["std"]
    args.output_dir.mkdir(parents=True, exist_ok=False)

    model = load_model().eval().to(device)
    indices = {n: frame_indices(n) for n in args.frames}
    print(f"{args.split}: {len(rows)} videos, {args.frames} frames, device={device}.", flush=True)
    warmup(model, video_dir / rows["FileName"].iloc[0], indices, mean, std, device)
    rng = np.random.default_rng(SEED)
    records = []
    for i, row in enumerate(rows.itertuples(index=False), start=1):
        # Change trial order per video to spread decode/cache and GPU order effects.
        for count in rng.permutation(args.frames):
            result = measure_video(model, video_dir / row.FileName, indices[count],
                                   mean, std, device, args.repeats)
            records.append((row.FileName, row.EF, count, *result))
        if i % 6 == 0 or i == len(rows):
            print(f"Completed {i}/{len(rows)} videos.", flush=True)

    raw = pd.DataFrame(records, columns=[
        "FileName", "EF", "frames", "prediction", "model_ms", "pipeline_ms"
    ])
    raw.to_csv(args.output_dir / "predictions.csv", index=False)
    metrics = summarize(raw)
    metrics.insert(0, "split", args.split)
    metrics.to_csv(metrics_path, index=False)
    if args.split == "VAL":
        choices = select_by_latency(metrics, args.latency_budgets_ms)
        choices.to_csv(args.output_dir / "budget_choices.csv", index=False)
        print(choices.to_string(index=False), flush=True)
    print(metrics[["frames", "mae_pp", "median_pipeline_ms", "pareto"]]
          .round(3).to_string(index=False), flush=True)
    plot_tradeoff(metrics, args.output_dir, args.split)


if __name__ == "__main__":
    main()
