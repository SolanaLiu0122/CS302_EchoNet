"""Rebuild the exact cohort manifests and compute TRAIN-only normalization."""

import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ef_data import DATA_DIR, PROJECT_ROOT, REFERENCE_DIR, select_splits, training_stats


SPLIT_COUNTS = {"TRAIN": 64, "VAL": 24, "TEST": 32, "ADDITIONAL_TEST": 64}
FRESH_SEED = 1302


def read_official_labels(data_dir):
    labels = pd.read_csv(data_dir / "FileList.csv", usecols=["FileName", "EF", "Split"])
    labels["Split"] = labels["Split"].str.strip().str.upper()
    labels["FileName"] = labels["FileName"].str.removesuffix(".avi") + ".avi"
    labels["EF"] = pd.to_numeric(labels["EF"], errors="coerce")
    if labels["FileName"].duplicated().any() or not labels["FileName"].str.fullmatch(
        r"(?i)0x[0-9a-f]+\.avi"
    ).all():
        raise SystemExit("FileList.csv contains unexpected or duplicate video names.")
    return labels


def select_project_cohorts(data_dir, labels):
    splits = select_splits(SimpleNamespace(data_dir=data_dir, train_count=64, val_count=24,
                                           test_count=32, min_train_per_ef_group=8))
    original = pd.concat([rows.assign(Split=split) for split, rows in splits.items()],
                         ignore_index=True)
    available = labels.loc[labels["Split"].eq("TEST")
                           & ~labels["FileName"].isin(original["FileName"])
                           & np.isfinite(labels["EF"])]
    available = available.sort_values("FileName").reset_index(drop=True)
    fresh = available.sample(n=SPLIT_COUNTS["ADDITIONAL_TEST"], random_state=FRESH_SEED)
    return pd.concat([original, fresh.assign(Split="ADDITIONAL_TEST")], ignore_index=True)


def read_saved_cohorts(path, labels):
    saved = pd.read_csv(path, usecols=["FileName", "Split"])
    saved = saved.merge(labels, on="FileName", how="left", sort=False,
                        validate="one_to_one", suffixes=("", "_official"))
    expected = saved["Split"].replace({"ADDITIONAL_TEST": "TEST"})
    if not expected.eq(saved["Split_official"]).all():
        raise SystemExit("The supplied local video list conflicts with official dataset splits.")
    return saved[["FileName", "EF", "Split"]]


def verify(cohorts):
    if (cohorts["Split"].value_counts().to_dict() != SPLIT_COUNTS
            or cohorts["FileName"].duplicated().any()
            or not np.isfinite(cohorts["EF"]).all()):
        raise SystemExit("Expected 184 unique videos and the recorded cohort counts.")
    lines = "".join(f"{row.Split},{row.FileName}\n" for row in cohorts.itertuples(index=False))
    found = hashlib.sha256(lines.encode()).hexdigest()
    expected = (PROJECT_ROOT / "results" / "split_fingerprint.sha256").read_text().strip()
    if found != expected:
        raise SystemExit("The video selection differs from the reported runs. "
                         "Use the original FileList.csv order or --video-list with the saved list.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--video-list", type=Path,
                        help="Optional local CSV with the exact, ordered FileName and Split columns.")
    parser.add_argument("--list-only", action="store_true",
                        help="Write selection and AVI paths without reading any videos.")
    args = parser.parse_args()

    official = read_official_labels(args.data_dir)
    if args.video_list is None:
        cohorts = select_project_cohorts(args.data_dir, official)
    else:
        cohorts = read_saved_cohorts(args.video_list, official)
    verify(cohorts)

    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    original = cohorts.loc[cohorts["Split"] != "ADDITIONAL_TEST"]
    original[["FileName", "EF", "Split"]].to_csv(REFERENCE_DIR / "selected_videos.csv", index=False)
    fresh = cohorts.loc[cohorts["Split"] == "ADDITIONAL_TEST", ["FileName", "EF"]]
    fresh.to_csv(PROJECT_ROOT / "fresh_ef_test_manifest.csv", index=False)

    paths = [f"Videos/{name}" for name in cohorts["FileName"]]
    missing = [path for path in paths if not (args.data_dir / path).is_file()]
    for name, values in (("used_video_paths.txt", paths), ("missing_video_paths.txt", missing)):
        (REFERENCE_DIR / name).write_text("".join(f"{path}\n" for path in values))
    print(f"Verified membership for {len(paths)} videos. Missing AVIs: {len(missing)}.")
    print(f"Video lists: {REFERENCE_DIR}")
    if args.list_only:
        return
    if missing:
        raise SystemExit("Place the listed files in Videos/ before computing normalization.")

    train = original.loc[original["Split"] == "TRAIN"]
    mean, std = training_stats(args.data_dir / "Videos", train)
    np.savez(REFERENCE_DIR / "normalization.npz", mean=mean, std=std)
    print(f"Saved TRAIN-only normalization to {REFERENCE_DIR / 'normalization.npz'}")


if __name__ == "__main__":
    main()
