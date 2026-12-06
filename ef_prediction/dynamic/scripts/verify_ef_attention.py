"""Document the EF hybrid test effect and isolate cross-time attention in training."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SEEDS = (302, 303, 304)
BOOTSTRAP_SEED = 1302
RESAMPLES = 10000


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("analyze", "train"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    return parser.parse_args()


def read_predictions(path, names):
    table = pd.read_csv(path, usecols=["FileName", "EF", *names])
    if (table.empty or table["FileName"].duplicated().any()
            or not np.isfinite(table[["EF", *names]].to_numpy()).all()):
        raise SystemExit(f"Invalid or duplicate predictions in {path}.")
    return table


def paired_deltas(table, control, candidate):
    labels = table["EF"].to_numpy()
    return np.abs(table[candidate].to_numpy() - labels) - np.abs(
        table[control].to_numpy() - labels
    )


def bootstrap_ci(strata):
    """Pair models by video and preserve each cohort's original sample size."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sums = np.zeros(RESAMPLES)
    n = 0
    for delta in strata:
        picks = rng.integers(0, len(delta), size=(RESAMPLES, len(delta)))
        sums += delta[picks].sum(axis=1)
        n += len(delta)
    return np.quantile(sums / n, [0.025, 0.975])


def summarize_delta(label, strata):
    delta = np.concatenate(strata)
    lo, hi = bootstrap_ci(strata)
    return (label, len(delta), delta.mean(), lo, hi,
            (delta < -1e-6).sum(), (delta > 1e-6).sum())


def analyze():
    old = read_predictions(ROOT / "output/ef_hybrid_gpu/test_predictions.csv",
                           ["standard", "hybrid"])
    new = read_predictions(ROOT / "output/ef_hybrid_fresh_test/test_predictions.csv",
                           ["layer4_tuned_standard", "layer4_tuned_hybrid"])
    if set(old["FileName"]) & set(new["FileName"]):
        raise SystemExit("The earlier and later TEST cohorts overlap.")
    earlier = paired_deltas(old, "standard", "hybrid")
    later = paired_deltas(new, "layer4_tuned_standard", "layer4_tuned_hybrid")
    test = pd.DataFrame([
        summarize_delta("earlier_test", [earlier]),
        summarize_delta("later_test", [later]),
        summarize_delta("combined_stratified", [earlier, later]),
    ], columns=["cohort", "n", "hybrid_minus_standard_mae_pp", "ci_low_pp", "ci_high_pp",
                "hybrid_better_n", "standard_better_n"])

    original_names = ("late_after_layer3", "early_after_layer2")
    restricted_names = tuple(f"{name}_within_time_only" for name in original_names)
    val = read_predictions(ROOT / "output/ef_attention_depth_val/val_predictions.csv",
                           [*original_names, *restricted_names])
    mask_records = []
    for name, masked_name in zip(original_names, restricted_names):
        shift = (val[masked_name] - val[name]).abs().to_numpy()
        delta = paired_deltas(val, name, masked_name)
        lo, hi = bootstrap_ci([delta])
        mask_records.append((
            name, len(val), shift.mean(), np.median(shift), np.quantile(shift, .9),
            shift.max(), delta.mean(), lo, hi, (delta < -1e-6).sum(), (delta > 1e-6).sum(),
        ))
    diagnostic = pd.DataFrame(mask_records, columns=[
        "model", "n", "mean_abs_prediction_shift_pp", "median_abs_prediction_shift_pp",
        "p90_abs_prediction_shift_pp", "max_abs_prediction_shift_pp",
        "masked_minus_normal_mae_pp", "ci_low_pp", "ci_high_pp",
        "masked_better_n", "normal_better_n",
    ])

    output = ROOT / "output/ef_attention_final_analysis"
    output.mkdir(parents=True, exist_ok=True)
    test.to_csv(output / "paired_test_effect.csv", index=False)
    diagnostic.to_csv(output / "val_mask_per_video_summary.csv", index=False)
    print("TEST | Negative means the hybrid made smaller errors.")
    print(test.round(4).to_string(index=False), flush=True)
    print("VAL | Absolute prediction shift measures how much the output itself changed.")
    print(diagnostic.round(4).to_string(index=False), flush=True)


def train_controls(device_name):
    from types import SimpleNamespace

    import torch
    from torch import nn
    from torch.utils.data import DataLoader

    from eval_ef_frame_budget import DATA_DIR, load_model
    from train_ef_attention_depth import block_cross_time_attention
    from train_ef_hybrid import EFTail, TemporalBlock, extract_layer3, predict

    if device_name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Open the GPU JupyterLab session.")
    device = torch.device(device_name)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    # Fix the epoch in advance, matching the original frozen-backbone hybrid selection.
    epochs, batch_size = 3, 1
    args = SimpleNamespace(batch_size=batch_size)
    reference = ROOT / "output/ef_data"
    manifest = pd.read_csv(reference / "selected_videos.csv")
    rows = {name: manifest.loc[manifest["Split"] == name, ["FileName", "EF"]].copy()
            for name in ("TRAIN", "VAL")}
    if any(table.empty for table in rows.values()):
        raise SystemExit("The reference manifest needs TRAIN and VAL rows.")
    with np.load(reference / "normalization.npz") as stats:
        mean, std = stats["mean"], stats["std"]
    backbone = load_model().requires_grad_(False).eval()
    prefix = nn.Sequential(backbone.stem, backbone.layer1, backbone.layer2, backbone.layer3)
    prefix.eval().to(device)
    cache = {}
    for name, table in rows.items():
        print(f"Caching {name} layer3 features for {len(table)} videos.", flush=True)
        cache[name] = extract_layer3(prefix, DATA_DIR / "Videos", table, mean, std, batch_size, device)
    prefix.cpu()
    _, channels, length, _, _ = cache["TRAIN"].tensors[0].shape

    output = ROOT / "output/ef_attention_final_training"
    output.mkdir(parents=True, exist_ok=False)
    row_count = len(rows["VAL"])
    labels = cache["VAL"].tensors[1].numpy()
    records = []
    history = []
    per_seed = []
    seed_deltas = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        initial = EFTail(backbone, TemporalBlock(channels, length), tune_layer4=False)
        predictions = {}
        for mode in ("full", "diagonal"):
            model = deepcopy(initial).to(device)
            handle = None
            if mode == "diagonal":
                handle = model.bridge.attention.register_forward_pre_hook(
                    block_cross_time_attention, with_kwargs=True
                )
            loader = DataLoader(cache["TRAIN"], batch_size=batch_size, shuffle=True,
                                generator=torch.Generator().manual_seed(seed))
            optimizer = torch.optim.AdamW([
                {"params": model.fc.parameters(), "lr": 1e-4},
                {"params": model.bridge.parameters(), "lr": 3e-4},
            ], weight_decay=1e-4)
            try:
                for epoch in range(1, epochs + 1):
                    model.train()
                    model.layer4.eval()
                    total = 0.0
                    for features, ef in loader:
                        optimizer.zero_grad(set_to_none=True)
                        scores = model(features.to(device))
                        loss = nn.functional.mse_loss(scores, ef.to(device))
                        if not torch.isfinite(loss).item():
                            raise RuntimeError(f"Non-finite training loss in {mode}, seed {seed}")
                        loss.backward()
                        optimizer.step()
                        total += loss.item() * len(ef)
                    prediction = predict(model, cache["VAL"], args, device).numpy()
                    val_mae = np.abs(prediction - labels).mean()
                    history.append((seed, mode, epoch, total / len(loader.dataset), val_mae))
                    print(f"seed={seed} {mode} epoch={epoch}: VAL MAE={val_mae:.3f} pp",
                          flush=True)
                predictions[mode] = prediction
            finally:
                if handle is not None:
                    handle.remove()
                model.cpu()

        delta = np.abs(predictions["full"] - labels) - np.abs(predictions["diagonal"] - labels)
        seed_deltas.append(delta)
        per_seed.append((seed, row_count, epochs, np.abs(predictions["full"] - labels).mean(),
                         np.abs(predictions["diagonal"] - labels).mean(), delta.mean()))
        for i, name in enumerate(rows["VAL"]["FileName"]):
            records.append((seed, name, labels[i], predictions["full"][i],
                            predictions["diagonal"][i], delta[i]))

    seeds = pd.DataFrame(per_seed, columns=[
        "seed", "n_val", "fixed_epoch", "full_val_mae_pp", "diagonal_val_mae_pp",
        "full_minus_diagonal_mae_pp",
    ])
    pd.DataFrame(history, columns=["seed", "condition", "epoch", "train_mse", "val_mae_pp"]).to_csv(
        output / "training_history.csv", index=False
    )
    pd.DataFrame(records, columns=[
        "seed", "FileName", "EF", "full_prediction", "diagonal_prediction", "full_minus_diagonal_abs_error_pp"
    ]).to_csv(output / "val_predictions.csv", index=False)
    seeds.to_csv(output / "seed_comparison.csv", index=False)
    # Resample videos after averaging each video's effect over the three fixed seeds.
    per_video = np.mean(seed_deltas, axis=0)
    lo, hi = bootstrap_ci([per_video])
    summary = pd.DataFrame([{
        "n_val": row_count, "n_seeds": len(SEEDS), "fixed_epoch": epochs,
        "mean_full_minus_diagonal_mae_pp": per_video.mean(), "video_ci_low_pp": lo,
        "video_ci_high_pp": hi, "seeds_favoring_full": (seeds["full_minus_diagonal_mae_pp"] < 0).sum(),
    }])
    summary.to_csv(output / "seed_summary.csv", index=False)
    print(seeds.round(4).to_string(index=False), flush=True)
    print(summary.round(4).to_string(index=False), flush=True)


def main():
    args = parse_args()
    if args.action == "analyze":
        analyze()
    else:
        train_controls(args.device)


if __name__ == "__main__":
    main()
