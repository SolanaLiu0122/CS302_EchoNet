"""Dice and IoU at one decision threshold on one split."""

import argparse
import os
import time

import numpy as np
import torch
import tqdm

import echonet
from val_baseline import load_model, pooled


def run_threshold(model, dataloader, device, threshold):
    large_inter_list = []
    large_union_list = []
    small_inter_list = []
    small_union_list = []
    total = 0.0
    n = 0
    model.eval()
    with torch.no_grad():
        for (_, (large_frame, small_frame, large_trace, small_trace)) in tqdm.tqdm(dataloader):
            large_frame = large_frame.to(device)
            large_trace = large_trace.to(device)
            logits = model(large_frame)["out"][:, 0]
            loss_large = torch.nn.functional.binary_cross_entropy_with_logits(logits, large_trace, reduction="sum")
            prediction = logits.detach().cpu().numpy() > threshold
            truth = large_trace.detach().cpu().numpy() > 0
            large_inter_list.extend(np.logical_and(prediction, truth).sum((1, 2)))
            large_union_list.extend(np.logical_or(prediction, truth).sum((1, 2)))

            small_frame = small_frame.to(device)
            small_trace = small_trace.to(device)
            logits = model(small_frame)["out"][:, 0]
            loss_small = torch.nn.functional.binary_cross_entropy_with_logits(logits, small_trace, reduction="sum")
            prediction = logits.detach().cpu().numpy() > threshold
            truth = small_trace.detach().cpu().numpy() > 0
            small_inter_list.extend(np.logical_and(prediction, truth).sum((1, 2)))
            small_union_list.extend(np.logical_or(prediction, truth).sum((1, 2)))

            total += ((loss_large + loss_small) / 2).item()
            n += large_trace.size(0)
    return (
        total / n / 112 / 112,
        np.array(large_inter_list),
        np.array(large_union_list),
        np.array(small_inter_list),
        np.array(small_union_list),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--weights", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--mean", default=None)
    parser.add_argument("--std", default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()
    threshold = args.threshold
    split = args.split

    data_dir = "/dkucc/group/courses/cs302-2627-s2/rl384/EchoNet-Dynamic"
    weights = args.weights or "/dkucc/group/courses/cs302-2627-s2/rl384/dynamic/weights/deeplabv3_resnet50_random.pt"
    output_dir = args.output_dir or os.path.join(os.path.dirname(__file__), "output", "baseline")
    os.makedirs(output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, "split:", split, "threshold:", threshold, flush=True)
    print("weights:", weights, flush=True)
    np.random.seed(0)
    torch.manual_seed(0)
    if args.mean and args.std:
        mean = np.load(args.mean)
        std = np.load(args.std)
    else:
        mean, std = echonet.utils.get_mean_and_std(
            echonet.datasets.Echo(root=data_dir, split="train"),
            samples=128,
            batch_size=8,
            num_workers=0,
        )
    dataset = echonet.datasets.Echo(
        root=data_dir,
        split=split,
        target_type=["LargeFrame", "SmallFrame", "LargeTrace", "SmallTrace"],
        mean=mean,
        std=std,
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    model = load_model(weights, device)

    started = time.perf_counter()
    loss, large_inter, large_union, small_inter, small_union = run_threshold(model, loader, device, threshold)
    elapsed = time.perf_counter() - started

    large_dice, large_iou = pooled(large_inter, large_union)
    small_dice, small_iou = pooled(small_inter, small_union)
    overall_dice, overall_iou = pooled(
        np.concatenate((large_inter, small_inter)),
        np.concatenate((large_union, small_union)),
    )
    frames = len(dataset) * 2
    tag = str(threshold).replace("-", "m").replace(".", "p")
    lines = [
        "split: {}".format(split),
        "threshold: logit > {}".format(threshold),
        "videos: {}".format(len(dataset)),
        "frames: {}".format(frames),
        "device: {}".format(device),
        "loss: {:.6f}".format(float(loss)),
        "dice_overall: {:.6f}".format(overall_dice),
        "dice_large: {:.6f}".format(large_dice),
        "dice_small: {:.6f}".format(small_dice),
        "iou_overall: {:.6f}".format(overall_iou),
        "iou_large: {:.6f}".format(large_iou),
        "iou_small: {:.6f}".format(small_iou),
        "seconds_total: {:.2f}".format(elapsed),
        "seconds_per_frame: {:.4f}".format(elapsed / frames),
    ]
    report = "\n".join(lines)
    print(report, flush=True)
    path = os.path.join(output_dir, "{}_threshold_{}.txt".format(split, tag))
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(report + "\n")
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
