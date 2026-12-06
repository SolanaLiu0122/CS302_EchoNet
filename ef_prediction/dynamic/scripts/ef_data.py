"""Shared EchoNet-Dynamic data, preprocessing and checkpoint helpers."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "redivis" / "EchoNet-Dynamic"
REFERENCE_DIR = PROJECT_ROOT / "output" / "ef_data"
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "r2plus1d_18_32_2_pretrained.pt"
SEED = 302
CLIP_FRAMES = 32
EF_EDGES = (-np.inf, 40, 55, np.inf)
EF_GROUPS = ("EF < 40", "40 <= EF < 55", "EF >= 55")


def load_model():
    from torchvision.models.video import r2plus1d_18

    if not CHECKPOINT_PATH.is_file():
        raise SystemExit(f"Missing official EF checkpoint: {CHECKPOINT_PATH}")
    try:
        from numpy._core.multiarray import scalar
    except ImportError:
        from numpy.core.multiarray import scalar

    model = r2plus1d_18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 1)
    # The legacy release contains NumPy scalars alongside the tensor state.
    with torch.serialization.safe_globals([
        (scalar, "numpy.core.multiarray.scalar"),
        np.dtype,
        type(np.dtype("float32")),
        type(np.dtype("float64")),
    ]):
        checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict({
        key.removeprefix("module."): value for key, value in checkpoint["state_dict"].items()
    })
    return model.eval()


def reference_splits(include_test):
    manifest = REFERENCE_DIR / "selected_videos.csv"
    if not manifest.is_file():
        raise SystemExit("Run prepare_ef_data.py to create the reference split.")
    data = pd.read_csv(manifest)
    names = ("TRAIN", "VAL", "TEST") if include_test else ("TRAIN", "VAL")
    return {name: data.loc[data["Split"] == name, ["FileName", "EF"]].reset_index(drop=True)
            for name in names}


def select_splits(args):
    labels = pd.read_csv(args.data_dir / "FileList.csv")
    split_names = labels["Split"].str.strip().str.upper()
    splits = {}
    for split, count in (
        ("TRAIN", args.train_count), ("VAL", args.val_count), ("TEST", args.test_count)
    ):
        if not count:
            continue
        candidates = labels.loc[split_names == split, ["FileName", "EF"]]
        if count > len(candidates):
            raise SystemExit(f"{split} has {len(candidates)} rows, fewer than {count}.")
        if split == "TRAIN" and args.min_train_per_ef_group:
            selected = sample_training_rows(candidates, count, args.min_train_per_ef_group)
        else:
            selected = candidates.sample(n=count, random_state=SEED)
        selected = selected.reset_index(drop=True)
        selected["FileName"] = selected["FileName"].str.removesuffix(".avi") + ".avi"
        selected["EF"] = pd.to_numeric(selected["EF"], errors="coerce")
        if not np.isfinite(selected["EF"]).all():
            raise SystemExit(f"{split} contains invalid EF labels.")
        splits[split] = selected
    names = pd.concat(splits.values(), ignore_index=True)["FileName"]
    if names.duplicated().any():
        raise SystemExit("A selected video appears more than once in FileList.csv.")
    return splits


def sample_training_rows(candidates, count, minimum):
    ef = pd.to_numeric(candidates["EF"], errors="coerce")
    candidates = candidates.loc[np.isfinite(ef)]
    group_ids = ef_group_ids(ef.loc[candidates.index].to_numpy())
    reserved = []
    for i, name in enumerate(EF_GROUPS):
        group = candidates.loc[group_ids == i]
        if len(group) < minimum:
            raise SystemExit(
                f"TRAIN group {name} has {len(group)} usable videos, fewer than {minimum}."
            )
        reserved.append(group.sample(n=minimum, random_state=SEED + i))
    required = pd.concat(reserved)
    remaining = candidates.drop(index=required.index)
    if len(candidates) < count:
        raise SystemExit(f"TRAIN has {len(candidates)} usable EF labels, fewer than {count}.")
    extra = remaining.sample(n=count - len(required), random_state=SEED + len(EF_GROUPS))
    return pd.concat([required, extra]).sample(frac=1, random_state=SEED)


def read_clip(path):
    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        # Read source frames 0–62 and retain every other frame.
        for index in range(2 * CLIP_FRAMES - 1):
            ok, frame = capture.read()
            if not ok:
                break
            if index % 2 == 0:
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    if not frames:
        raise RuntimeError(f"Could not decode any frames from {path}")
    return np.stack(frames)


def training_stats(video_dir, rows):
    channel_sum = np.zeros(3, dtype=np.float64)
    channel_square_sum = np.zeros(3, dtype=np.float64)
    pixel_count = 0
    for name in rows["FileName"]:
        pixels = read_clip(video_dir / name).reshape(-1, 3)
        channel_sum += pixels.sum(axis=0, dtype=np.float64)
        channel_square_sum += np.einsum("ij,ij->j", pixels, pixels, dtype=np.float64)
        pixel_count += len(pixels)
    mean = channel_sum / pixel_count
    variance = channel_square_sum / pixel_count - mean**2
    return mean.astype(np.float32), np.sqrt(np.maximum(variance, 1e-12)).astype(np.float32)


class EchoClips(Dataset):
    def __init__(self, video_dir, rows, mean, std):
        self.video_dir = video_dir
        self.rows = list(rows.itertuples(index=False, name=None))
        self.mean = mean
        self.std = std

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        name, ef = self.rows[index]
        frames = read_clip(self.video_dir / name)
        # Pad short videos in normalized space and use the same window for both models.
        clip = np.zeros((CLIP_FRAMES, *frames.shape[1:]), dtype=np.float32)
        clip[:len(frames)] = (frames - self.mean) / self.std
        video_clip = torch.from_numpy(clip).permute(3, 0, 1, 2).contiguous()
        return video_clip, np.float32(ef), index


def ef_group_ids(labels):
    return np.searchsorted(EF_EDGES[1:-1], labels, side="right")


