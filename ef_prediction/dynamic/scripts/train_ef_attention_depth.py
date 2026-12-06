"""Compare temporal attention after layer2 and layer3 on the same EF split."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from eval_ef_frame_budget import DATA_DIR, PROJECT_ROOT, load_model
from train_ef_hybrid import EFTail, TemporalBlock, extract_layer3, predict, train_tail
from ef_data import SEED


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--reference-dir", type=Path,
                        default=PROJECT_ROOT / "output" / "ef_data")
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "output" / "ef_attention_depth_val")
    args = parser.parse_args()
    if min(args.batch_size, args.epochs) < 1:
        parser.error("Batch size and epochs must be positive.")
    args.tune_layer4 = False
    return args


class Layer2Tail(EFTail):
    def __init__(self, backbone, bridge, early):
        super().__init__(backbone, bridge, tune_layer4=False)
        self.layer3 = deepcopy(backbone.layer3).requires_grad_(False)
        self.early = early

    def train(self, mode=True):
        super().train(mode)
        self.layer3.eval()
        self.layer4.eval()
        return self

    def forward(self, features):
        if self.early:
            x = self.layer3(self.bridge(features))
        else:
            x = self.bridge(self.layer3(features))
        return self.fc(self.avgpool(self.layer4(x)).flatten(1)).flatten()


def block_cross_time_attention(module, args, kwargs):
    query = args[0]
    n = query.shape[1]
    kwargs["attn_mask"] = ~torch.eye(n, dtype=torch.bool, device=query.device)
    return args, kwargs


def evaluate_variant(name, model, cache, args, device, history):
    epoch = train_tail(name, model, cache["TRAIN"], cache["VAL"], args, device, history)
    model.to(device)
    prediction = predict(model, cache["VAL"], args, device).numpy()
    diagnostic = None
    if isinstance(model.bridge, TemporalBlock):
        hook = model.bridge.attention.register_forward_pre_hook(
            block_cross_time_attention, with_kwargs=True
        )
        try:
            diagnostic = predict(model, cache["VAL"], args, device).numpy()
        finally:
            hook.remove()
    model.cpu()
    return epoch, prediction, diagnostic


def main():
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Run inside the GPU session.")
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(SEED)

    manifest = pd.read_csv(args.reference_dir / "selected_videos.csv")
    rows = {name: manifest.loc[manifest["Split"] == name, ["FileName", "EF"]].copy()
            for name in ("TRAIN", "VAL")}
    for name, table in rows.items():
        if table.empty:
            raise SystemExit(f"No {name} rows in the reference manifest.")
    with np.load(args.reference_dir / "normalization.npz") as stats:
        mean, std = stats["mean"], stats["std"]

    backbone = load_model().requires_grad_(False).eval()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    video_dir = args.data_dir / "Videos"
    # The existing cache helper accepts any frozen prefix. Here the prefix ends at layer2.
    prefix = nn.Sequential(backbone.stem, backbone.layer1, backbone.layer2).eval().to(device)
    cache = {}
    for name, table in rows.items():
        print(f"{name}: caching layer2 features for {len(table)} videos.", flush=True)
        cache[name] = extract_layer3(prefix, video_dir, table, mean, std, args.batch_size, device)
    prefix.cpu()

    example = cache["TRAIN"].tensors[0][:1]
    with torch.no_grad():
        late_example = backbone.layer3(example)
    early_shape, late_shape = example.shape[1:], late_example.shape[1:]
    print(f"Feature shapes [C, T, H, W]: layer2={tuple(early_shape)}, "
          f"layer3={tuple(late_shape)}", flush=True)
    variants = {
        "standard": (nn.Identity(), False, 0),
        "late_after_layer3": (TemporalBlock(late_shape[0], late_shape[1]), False, late_shape[1]),
        "early_after_layer2": (TemporalBlock(early_shape[0], early_shape[1]), True, early_shape[1]),
    }

    labels = cache["VAL"].tensors[1].numpy()
    predictions = rows["VAL"].copy()
    metrics = []
    history = []
    diagnostics = []
    for name, (bridge, early, n_positions) in variants.items():
        model = Layer2Tail(backbone, bridge, early)
        epoch, prediction, restricted = evaluate_variant(name, model, cache, args, device, history)
        predictions[name] = prediction
        mae = np.mean(np.abs(prediction - labels))
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        metrics.append((name, n_positions, n_params, len(labels), epoch, mae))
        if restricted is not None:
            predictions[f"{name}_within_time_only"] = restricted
            restricted_mae = np.mean(np.abs(restricted - labels))
            diagnostics.append((name, mae, restricted_mae, restricted_mae - mae))

    metrics = pd.DataFrame(metrics, columns=[
        "model", "attention_time_positions", "trainable_params", "n", "best_epoch", "val_mae_pp"
    ])
    diagnostics = pd.DataFrame(diagnostics, columns=[
        "model", "normal_val_mae_pp", "diagonal_attention_val_mae_pp", "delta_pp"
    ])
    metrics.to_csv(args.output_dir / "metrics.csv", index=False)
    diagnostics.to_csv(args.output_dir / "temporal_diagnostic.csv", index=False)
    predictions.to_csv(args.output_dir / "val_predictions.csv", index=False)
    pd.DataFrame(history, columns=["model", "epoch", "train_mse", "val_mae_pp"]).to_csv(
        args.output_dir / "training_history.csv", index=False
    )
    print(metrics.round(3).to_string(index=False), flush=True)
    print(diagnostics.round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
