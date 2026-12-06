"""Evaluate the locked R(2+1)D-18 and temporal-Transformer checkpoints."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from eval_ef_frame_budget import (
    CLIP_FRAMES, DATA_DIR, PROJECT_ROOT, frame_indices, load_model, measure_video, warmup,
)
from eval_ef_fresh_test import missing_videos, test_candidates, validate
from train_ef_hybrid import EFTail, TemporalBlock


SEED = 302
CONFIGS = {
    "layer4_frozen": ("frozen_dir", "standard", "hybrid"),
    "layer4_tuned": ("tuned_dir", "standard", "hybrid"),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--reference-dir", type=Path,
                        default=PROJECT_ROOT / "output/ef_data")
    parser.add_argument("--manifest", type=Path,
                        default=PROJECT_ROOT / "fresh_ef_test_manifest.csv")
    parser.add_argument("--frozen-dir", type=Path,
                        default=PROJECT_ROOT / "output/ef_hybrid_frozen_layer4")
    parser.add_argument("--tuned-dir", type=Path,
                        default=PROJECT_ROOT / "output/ef_hybrid_gpu")
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "output/ef_hybrid_fresh_test")
    return parser.parse_args()


def train_val_rows(directory):
    data = pd.read_csv(directory / "selected_videos.csv")
    rows = data.loc[data["Split"].isin(["TRAIN", "VAL"]), ["FileName", "EF", "Split"]]
    return rows.sort_values(["Split", "FileName"]).reset_index(drop=True)


def check_setup(selected, args):
    validate(selected, test_candidates(args))
    frozen = train_val_rows(args.frozen_dir)
    tuned = train_val_rows(args.tuned_dir)
    if not frozen.equals(tuned) or not frozen["Split"].eq("TRAIN").any():
        raise SystemExit("The two training runs do not use the same TRAIN/VAL rows.")
    earlier = pd.read_csv(args.tuned_dir / "selected_videos.csv")
    if set(selected["FileName"]) & set(earlier["FileName"]):
        raise SystemExit("The new TEST manifest overlaps an earlier hybrid experiment.")
    missing = missing_videos(selected, args.data_dir)
    if missing:
        raise SystemExit(f"{len(missing)} TEST videos missing, including {missing[0]}.")
    with np.load(args.frozen_dir / "normalization.npz") as a, np.load(
        args.tuned_dir / "normalization.npz"
    ) as b:
        np.testing.assert_allclose(a["mean"], b["mean"])
        np.testing.assert_allclose(a["std"], b["std"])
        return a["mean"], a["std"]


def load_checkpoints(args, device):
    backbone = load_model().requires_grad_(False).eval()
    prefix = nn.Sequential(backbone.stem, backbone.layer1, backbone.layer2, backbone.layer3)
    models, best_epochs = {}, {}
    for regime, (option, *names) in CONFIGS.items():
        directory = getattr(args, option)
        validation = pd.read_csv(directory / "metrics.csv")
        for name in names:
            path = directory / f"{name}.pt"
            if not path.is_file():
                raise SystemExit(f"Missing checkpoint: {path}")
            state = torch.load(path, map_location="cpu", weights_only=True)
            if name == "hybrid":
                bridge = TemporalBlock(
                    channels=state["bridge.down.weight"].shape[1],
                    length=state["bridge.positions"].shape[1],
                    width=state["bridge.positions"].shape[2],
                )
            else:
                bridge = nn.Identity()
            tail = EFTail(backbone, bridge).requires_grad_(False)
            tail.load_state_dict(state)
            full_name = f"{regime}_{name}"
            models[full_name] = nn.Sequential(prefix, tail).eval().to(device)
            best_epochs[full_name] = validation.loc[
                (validation["split"] == "VAL") & (validation["model"] == name)
                & (validation["ef_group"] == "overall"), "best_epoch"
            ].item()
    return models, best_epochs


def summarize(table, best_epochs):
    errors = {name: (table[name] - table["EF"]).abs().to_numpy()
              for name in best_epochs}
    metrics = []
    comparisons = []
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(table), size=(10000, len(table)))
    for regime in CONFIGS:
        control, hybrid = (f"{regime}_{name}" for name in ("standard", "hybrid"))
        for name in (control, hybrid):
            metrics.append((name, len(table), best_epochs[name], errors[name].mean(),
                            table[f"{name}_model_ms"].median(),
                            table[f"{name}_pipeline_ms"].median()))
        delta = errors[hybrid] - errors[control]
        lo, hi = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
        comparisons.append((regime, len(delta), delta.mean(), lo, hi,
                            (delta < 0).sum(), (delta > 0).sum()))
    return pd.DataFrame(metrics, columns=[
        "model", "n", "best_val_epoch", "test_mae_pp", "median_model_ms", "median_pipeline_ms"
    ]), pd.DataFrame(comparisons, columns=[
        "regime", "n", "extra_mae_hybrid_pp", "ci_low_pp", "ci_high_pp",
        "hybrid_better_n", "standard_better_n"
    ])


def main():
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Open the GPU JupyterLab session.")
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    selected = pd.read_csv(args.manifest)
    mean, std = check_setup(selected, args)
    models, best_epochs = load_checkpoints(args, device)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    indices = frame_indices(CLIP_FRAMES)
    videos = args.data_dir / "Videos"
    first = videos / selected["FileName"].iloc[0]
    for model in models.values():
        warmup(model, first, {CLIP_FRAMES: indices}, mean, std, device)

    rng = np.random.default_rng(SEED)
    records = []
    for i, row in enumerate(selected.itertuples(index=False), 1):
        record = {"FileName": row.FileName, "EF": row.EF}
        for name in rng.permutation(list(models)):
            result = measure_video(models[name], videos / row.FileName, indices,
                                   mean, std, device, 3)
            record[name], record[f"{name}_model_ms"], record[f"{name}_pipeline_ms"] = result
        records.append(record)
        if i % 8 == 0 or i == len(selected):
            print(f"Completed {i}/{len(selected)} hybrid TEST videos.", flush=True)

    table = pd.DataFrame(records)
    table.to_csv(args.output_dir / "test_predictions.csv", index=False)
    metrics, comparisons = summarize(table, best_epochs)
    metrics.to_csv(args.output_dir / "metrics.csv", index=False)
    comparisons.to_csv(args.output_dir / "comparisons.csv", index=False)
    print(metrics.round(3).to_string(index=False), flush=True)
    print(comparisons.round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
