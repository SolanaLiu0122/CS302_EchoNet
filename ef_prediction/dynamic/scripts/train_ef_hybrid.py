"""Compare R(2+1)D-18 with and without a temporal Transformer before layer4."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ef_data import DATA_DIR, PROJECT_ROOT, load_model
from ef_data import (
    EF_GROUPS,
    SEED,
    EchoClips,
    ef_group_ids,
    reference_splits,
    training_stats,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--evaluate-original-test", action="store_true")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--tune-layer4", action="store_true",
                        help="Fine-tune layer4 in both trainable comparisons.")
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "output" / "ef_hybrid")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error("Epochs and batch size must be positive.")
    return args


class TemporalBlock(nn.Module):
    def __init__(self, channels, length, width=64, heads=4):
        super().__init__()
        self.down = nn.Linear(channels, width)
        self.positions = nn.Parameter(torch.zeros(1, length, width))
        self.norm1 = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(),
                                 nn.Linear(2 * width, width))
        self.up = nn.Linear(width, channels)
        # The new residual branch starts at zero, preserving the pretrained output.
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        batch, channels, time, height, width = x.shape
        # Each spatial location has its own time sequence. Projection parameters
        # are shared across locations, and queries never attend across space.
        tokens = x.permute(0, 3, 4, 2, 1).reshape(batch * height * width, time, channels)
        hidden = self.down(tokens) + self.positions
        qkv = self.norm1(hidden)
        attended, _ = self.attention(qkv, qkv, qkv, need_weights=False)
        hidden = hidden + attended
        hidden = hidden + self.ffn(self.norm2(hidden))
        update = self.up(hidden).reshape(batch, height, width, time, channels)
        return x + update.permute(0, 4, 3, 1, 2)


class EFTail(nn.Module):
    def __init__(self, backbone, bridge, tune_layer4=False):
        super().__init__()
        self.bridge = bridge
        self.layer4 = deepcopy(backbone.layer4).requires_grad_(tune_layer4)
        self.avgpool = deepcopy(backbone.avgpool)
        self.fc = deepcopy(backbone.fc).requires_grad_(True)

    def forward(self, feature_map):
        x = self.layer4(self.bridge(feature_map))
        return self.fc(self.avgpool(x).flatten(1)).flatten()


@torch.no_grad()
def extract_layer3(prefix, video_dir, rows, mean, std, batch_size, device):
    dataset = EchoClips(video_dir, rows, mean, std)
    loader = DataLoader(dataset, batch_size=batch_size)
    labels = []
    cache = []
    for videos, ef, _ in loader:
        cache.append(prefix(videos.to(device)).cpu())
        labels.append(ef)
    return TensorDataset(torch.cat(cache), torch.cat(labels))


@torch.no_grad()
def predict(model, dataset, args, device):
    model.eval()
    predictions = []
    for features, _ in DataLoader(dataset, batch_size=args.batch_size):
        predictions.append(model(features.to(device)).cpu())
    scores = torch.cat(predictions)
    if not torch.isfinite(scores).all().item():
        raise RuntimeError("Non-finite EF predictions. Check inputs and learning rates.")
    return scores


def train_tail(name, model, train, val, args, device, history):
    model.to(device)
    train_loader = DataLoader(
        train, batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    optimizer_groups = [{"params": model.fc.parameters(), "lr": 1e-4}]
    if args.tune_layer4:
        optimizer_groups.append({"params": model.layer4.parameters(), "lr": 1e-5})
    if isinstance(model.bridge, TemporalBlock):
        optimizer_groups.append({"params": model.bridge.parameters(), "lr": 3e-4})
    optimizer = torch.optim.AdamW(optimizer_groups, weight_decay=1e-4)

    val_labels = val.tensors[1]
    best_epoch = 0
    best_mae = (predict(model, val, args, device) - val_labels).abs().mean().item()
    best_path = args.output_dir / f"{name}.pt"
    torch.save(model.state_dict(), best_path)
    history.append((name, 0, np.nan, best_mae))
    print(f"{name} epoch 0: VAL MAE={best_mae:.3f} pp", flush=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        # Keep pretrained BatchNorm running statistics fixed even when layer4 is tuned.
        model.layer4.eval()
        squared_error = 0.0
        for features, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            predictions = model(features.to(device))
            loss = nn.functional.mse_loss(predictions, labels.to(device))
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"{name} produced a non-finite loss.")
            loss.backward()
            optimizer.step()
            squared_error += loss.item() * len(labels)

        val_mae = (predict(model, val, args, device) - val_labels).abs().mean().item()
        train_mse = squared_error / len(train)
        history.append((name, epoch, train_mse, val_mae))
        print(f"{name} epoch {epoch}: TRAIN MSE={train_mse:.3f}, "
              f"VAL MAE={val_mae:.3f} pp", flush=True)
        if val_mae < best_mae:
            best_epoch, best_mae = epoch, val_mae
            torch.save(model.state_dict(), best_path)

    print(f"{name} selected epoch {best_epoch}: VAL MAE={best_mae:.3f} pp", flush=True)
    model.cpu().load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True))
    return best_epoch


def evaluate(models, datasets, splits, best_epochs, args, device):
    records = []
    for split, dataset in datasets.items():
        labels = dataset.tensors[1]
        group_ids = ef_group_ids(labels.numpy())
        table = splits[split].copy()
        for name, model in models.items():
            predictions = predict(model.to(device), dataset, args, device).numpy()
            model.cpu()
            table[name] = predictions
            errors = np.abs(predictions - labels.numpy())
            count, mae = len(errors), errors.mean()
            print(f"{split} {name}: MAE={mae:.3f} pp", flush=True)
            records.append((split, name, "overall", count, mae, best_epochs[name]))
            for group_id, group in enumerate(EF_GROUPS):
                group_errors = errors[group_ids == group_id]
                mae = group_errors.mean() if len(group_errors) else np.nan
                records.append((split, name, group, len(group_errors), mae, best_epochs[name]))
        table.to_csv(args.output_dir / f"{split.lower()}_predictions.csv", index=False)
    columns = ["split", "model", "ef_group", "n", "mae_pp", "best_epoch"]
    pd.DataFrame(records, columns=columns).to_csv(args.output_dir / "metrics.csv", index=False)


def main():
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable in this terminal. Open the GPU JupyterLab session.")
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(SEED)

    splits = reference_splits(include_test=args.evaluate_original_test)
    video_dir = args.data_dir / "Videos"
    missing = [name for rows in splits.values() for name in rows["FileName"]
               if not (video_dir / name).is_file()]
    if missing:
        preview = ", ".join(missing[:4])
        raise SystemExit(f"Missing {len(missing)} AVI files in {video_dir}, including {preview}.")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "settings.json").write_text(
        json.dumps(vars(args), default=str, indent=2) + "\n"
    )
    pd.concat([rows.assign(Split=split) for split, rows in splits.items()]).to_csv(
        args.output_dir / "selected_videos.csv", index=False
    )

    print(f"Device: {device}. Computing TRAIN normalization.", flush=True)
    mean, std = training_stats(video_dir, splits["TRAIN"])
    np.savez(args.output_dir / "normalization.npz", mean=mean, std=std)
    backbone = load_model().requires_grad_(False)
    prefix = nn.Sequential(backbone.stem, backbone.layer1, backbone.layer2, backbone.layer3)
    prefix.eval().to(device)
    cache = {}
    for split in ("TRAIN", "VAL"):
        print(f"Extracting layer3 features for {split}: {len(splits[split])} videos.", flush=True)
        cache[split] = extract_layer3(
            prefix, video_dir, splits[split], mean, std, args.batch_size, device
        )
    prefix.cpu()

    features, train_labels = cache["TRAIN"].tensors
    _, channels, length, _, _ = features.shape
    print(f"layer3 per-video feature shape: {tuple(features.shape[1:])}", flush=True)
    counts = np.bincount(ef_group_ids(train_labels.numpy()), minlength=len(EF_GROUPS))
    print(f"TRAIN counts by EF group: {counts.tolist()}", flush=True)
    models = {
        "pretrained": EFTail(backbone, nn.Identity()),
        "standard": EFTail(backbone, nn.Identity(), args.tune_layer4),
        "hybrid": EFTail(backbone, TemporalBlock(channels, length), args.tune_layer4),
    }

    # Ensure the hybrid starts with exactly the same EF predictions as the control.
    example = features[:1].to(device)
    with torch.no_grad():
        initial = [models[name].eval().to(device)(example).cpu()
                   for name in ("standard", "hybrid")]
        torch.testing.assert_close(initial[0], initial[1])
    for model in models.values():
        model.cpu()
    del example

    history = []
    best_epochs = {"pretrained": 0}
    for name in ("standard", "hybrid"):
        best_epochs[name] = train_tail(
            name, models[name], cache["TRAIN"], cache["VAL"], args, device, history
        )
    pd.DataFrame(history, columns=["model", "epoch", "train_mse", "val_mae_pp"]).to_csv(
        args.output_dir / "training_history.csv", index=False
    )

    evaluations = {"VAL": cache.pop("VAL")}
    del cache, features
    if "TEST" in splits:
        print(f"Extracting layer3 features for TEST: {len(splits['TEST'])} videos.", flush=True)
        evaluations["TEST"] = extract_layer3(
            prefix.to(device), video_dir, splits["TEST"], mean, std, args.batch_size, device
        )
        prefix.cpu()
    evaluate(models, evaluations, splits, best_epochs, args, device)


if __name__ == "__main__":
    main()
