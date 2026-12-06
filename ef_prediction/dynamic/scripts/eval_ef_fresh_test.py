"""Compare 32 and 24 frames with the same pretrained model on an additional test subset."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from eval_ef_frame_budget import (
    DATA_DIR, PROJECT_ROOT, frame_indices, load_model, measure_video, warmup,
)


SEED = 1302
MODELS = {
    "pretrained32": 32,
    "pretrained24": 24,
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--reference-dir", type=Path,
                        default=PROJECT_ROOT / "output" / "ef_data")
    parser.add_argument("--manifest", type=Path,
                        default=PROJECT_ROOT / "fresh_ef_test_manifest.csv")
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "output" / "ef_fresh_test")
    args = parser.parse_args()
    return args


def test_candidates(args):
    reference = pd.read_csv(args.reference_dir / "selected_videos.csv")
    if not reference["Split"].eq("TEST").any():
        raise SystemExit("The reference manifest must contain the already evaluated TEST subset.")
    seen = set(reference["FileName"].str.removesuffix(".avi"))
    labels = pd.read_csv(args.data_dir / "FileList.csv")
    labels["FileName"] = labels["FileName"].str.removesuffix(".avi")
    labels = labels.loc[labels["Split"].str.strip().str.upper().eq("TEST")
                        & ~labels["FileName"].isin(seen), ["FileName", "EF"]].copy()
    labels["EF"] = pd.to_numeric(labels["EF"], errors="coerce")
    labels = labels.loc[np.isfinite(labels["EF"])]
    if labels["FileName"].duplicated().any() or not labels["FileName"].str.fullmatch(
        r"(?i)0x[0-9a-f]+"
    ).all():
        raise SystemExit("Unexpected or duplicate video names in FileList.csv.")
    labels["FileName"] += ".avi"
    return labels.sort_values("FileName").reset_index(drop=True)


def validate(selected, candidates):
    if selected.empty or selected["FileName"].duplicated().any():
        raise SystemExit("Fresh TEST manifest must have unique rows.")
    check = selected.merge(candidates, on="FileName", suffixes=("_manifest", "_source"))
    if len(check) != len(selected) or not np.allclose(check["EF_manifest"], check["EF_source"], rtol=0, atol=1e-10):
        raise SystemExit("The fresh TEST manifest must match unseen official TEST rows.")


def missing_videos(selected, root):
    return [name for name in selected["FileName"] if not (root / "Videos" / name).is_file()]


def summarize(table):
    labels = table["EF"].to_numpy()
    errors = {name: (table[name] - labels).abs().to_numpy() for name in MODELS}
    metrics = []
    for name, count in MODELS.items():
        metrics.append((name, count, len(table), errors[name].mean(),
                        table[f"{name}_model_ms"].median(), table[f"{name}_pipeline_ms"].median(),
                        table[f"{name}_pipeline_ms"].quantile(0.9)))
    metrics = pd.DataFrame(metrics, columns=[
        "model", "frames", "n", "test_mae_pp", "median_model_ms", "median_pipeline_ms",
        "p90_pipeline_ms",
    ])
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(table), size=(10000, len(table)))
    comparisons = []
    for candidate, control in (("pretrained24", "pretrained32"),):
        delta = errors[candidate] - errors[control]
        lo, hi = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
        t0 = table[f"{control}_pipeline_ms"].median()
        t1 = table[f"{candidate}_pipeline_ms"].median()
        comparisons.append((candidate, control, delta.mean(), lo, hi, 100 * (1 - t1 / t0)))
    return metrics, pd.DataFrame(comparisons, columns=[
        "candidate", "control", "extra_mae_pp", "ci_low_pp", "ci_high_pp",
        "pipeline_time_saved_pct"
    ])


def evaluate(selected, args):
    missing = missing_videos(selected, args.data_dir)
    if missing:
        raise SystemExit(f"{len(missing)} fresh TEST videos missing, including {missing[0]}.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Open the GPU JupyterLab session.")
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    with np.load(args.reference_dir / "normalization.npz") as stats:
        mean, std = stats["mean"], stats["std"]
    model = load_model().eval().to(device)

    args.output_dir.mkdir(parents=True, exist_ok=False)
    video_dir = args.data_dir / "Videos"
    indices = {count: frame_indices(count) for count in MODELS.values()}
    first_video = video_dir / selected["FileName"].iloc[0]
    warmup(model, first_video, indices, mean, std, device)

    rng = np.random.default_rng(SEED)
    predictions = []
    for i, row in enumerate(selected.itertuples(index=False), 1):
        record = {"FileName": row.FileName, "EF": row.EF}
        for name in rng.permutation(list(MODELS)):
            result = measure_video(model, video_dir / row.FileName,
                                   indices[MODELS[name]], mean, std, device, 3)
            record[name], record[f"{name}_model_ms"], record[f"{name}_pipeline_ms"] = result
        predictions.append(record)
        if i % 8 == 0 or i == len(selected):
            print(f"Completed {i}/{len(selected)} fresh TEST videos.", flush=True)

    table = pd.DataFrame(predictions)
    table.to_csv(args.output_dir / "test_predictions.csv", index=False)
    metrics, comparisons = summarize(table)
    metrics.to_csv(args.output_dir / "metrics.csv", index=False)
    comparisons.to_csv(args.output_dir / "comparisons.csv", index=False)
    print(metrics.round(3).to_string(index=False), flush=True)
    print(comparisons.round(3).to_string(index=False), flush=True)


def main():
    args = parse_args()
    selected = pd.read_csv(args.manifest)
    validate(selected, test_candidates(args))
    evaluate(selected, args)


if __name__ == "__main__":
    main()
