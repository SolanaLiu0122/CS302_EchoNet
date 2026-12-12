"""Per-video Dice, failure rate, and HD95 for one checkpoint and one threshold.

Pooled Dice is written too, so it can be checked against an earlier result.
This script does not choose a threshold.
"""

import argparse
import os
import time

import cv2
import numpy as np
import torch
import tqdm
from scipy.ndimage import distance_transform_edt

import echonet
from val_baseline import load_model, pooled


EMPTY_DISTANCE = float(np.hypot(112, 112))


def contour(mask):
    mask_u8 = mask.astype(np.uint8)
    eroded = cv2.erode(mask_u8, np.ones((3, 3), np.uint8))
    return (mask_u8 == 1) & (eroded == 0)


def hd95(prediction, truth):
    """95th percentile of the symmetric contour-to-contour distance, in pixels."""
    predicted_contour = contour(prediction)
    truth_contour = contour(truth)
    if predicted_contour.sum() == 0 and truth_contour.sum() == 0:
        return 0.0
    if predicted_contour.sum() == 0 or truth_contour.sum() == 0:
        return EMPTY_DISTANCE
    predicted_to_truth = distance_transform_edt(~truth_contour)[predicted_contour]
    truth_to_predicted = distance_transform_edt(~predicted_contour)[truth_contour]
    return float(np.percentile(np.concatenate((predicted_to_truth, truth_to_predicted)), 95))


def run_split(model, dataloader, device, threshold):
    large_inter = []
    large_union = []
    small_inter = []
    small_union = []
    large_hd95 = []
    small_hd95 = []
    model.eval()
    with torch.no_grad():
        for (_, (large_frame, small_frame, large_trace, small_trace)) in tqdm.tqdm(dataloader):
            for frame, trace, inter_list, union_list, hd95_list in (
                (large_frame, large_trace, large_inter, large_union, large_hd95),
                (small_frame, small_trace, small_inter, small_union, small_hd95),
            ):
                logits = model(frame.to(device))["out"][:, 0]
                prediction = logits.detach().cpu().numpy() > threshold
                truth = trace.numpy() > 0
                inter_list.extend(np.logical_and(prediction, truth).sum((1, 2)))
                union_list.extend(np.logical_or(prediction, truth).sum((1, 2)))
                hd95_list.extend(hd95(prediction[index], truth[index]) for index in range(prediction.shape[0]))
    return (
        np.array(large_inter),
        np.array(large_union),
        np.array(small_inter),
        np.array(small_union),
        np.array(large_hd95),
        np.array(small_hd95),
    )


def video_dice(large_inter, large_union, small_inter, small_union):
    intersection = large_inter + small_inter
    denominator = large_union + large_inter + small_union + small_inter
    return 2 * intersection / denominator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--mean", required=True)
    parser.add_argument("--std", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, "split:", args.split, "threshold:", args.threshold, flush=True)
    print("weights:", args.weights, flush=True)

    dataset = echonet.datasets.Echo(
        root="/dkucc/group/courses/cs302-2627-s2/rl384/EchoNet-Dynamic",
        split=args.split,
        target_type=["LargeFrame", "SmallFrame", "LargeTrace", "SmallTrace"],
        mean=np.load(args.mean),
        std=np.load(args.std),
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    model = load_model(args.weights, device)

    started = time.perf_counter()
    large_inter, large_union, small_inter, small_union, large_hd95, small_hd95 = run_split(
        model, loader, device, args.threshold
    )
    elapsed = time.perf_counter() - started

    dice = video_dice(large_inter, large_union, small_inter, small_union)
    pooled_dice, _ = pooled(
        np.concatenate((large_inter, small_inter)),
        np.concatenate((large_union, small_union)),
    )
    frame_hd95 = np.concatenate((large_hd95, small_hd95))
    failed = int((dice < 0.5).sum())
    lines = [
        "split: {}".format(args.split),
        "tag: {}".format(args.tag),
        "weights: {}".format(args.weights),
        "threshold: logit > {}".format(args.threshold),
        "videos: {}".format(len(dataset)),
        "frames: {}".format(len(dataset) * 2),
        "dice_pooled: {:.6f}".format(pooled_dice),
        "dice_mean_video: {:.6f}".format(float(dice.mean())),
        "fail_count_dice_below_0.5: {}".format(failed),
        "fail_rate_dice_below_0.5: {:.6f}".format(failed / len(dataset)),
        "hd95_mean_frame: {:.4f}".format(float(frame_hd95.mean())),
        "seconds_total: {:.2f}".format(elapsed),
    ]
    report = "\n".join(lines)
    print(report, flush=True)
    summary_path = os.path.join(args.output_dir, "{}_{}_summary.txt".format(args.split, args.tag))
    with open(summary_path, "w", encoding="utf-8") as handle:
        handle.write(report + "\n")

    csv_path = os.path.join(args.output_dir, "{}_{}_videos.csv".format(args.split, args.tag))
    with open(csv_path, "w", encoding="utf-8") as handle:
        handle.write("Filename,Dice,HD95_ED,HD95_ES\n")
        for index, filename in enumerate(dataset.fnames):
            handle.write("{},{:.6f},{:.4f},{:.4f}\n".format(
                filename, dice[index], large_hd95[index], small_hd95[index]
            ))
    print("wrote", summary_path, flush=True)


if __name__ == "__main__":
    main()
