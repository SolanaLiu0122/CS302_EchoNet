"""Official DeepLabv3 baseline on the validation split only."""

import os
import time

import numpy as np
import torch
import torchvision

import echonet


def load_model(weights, device):
    try:
        model = torchvision.models.segmentation.deeplabv3_resnet50(
            weights=None, weights_backbone=None, aux_loss=False
        )
    except TypeError:
        model = torchvision.models.segmentation.deeplabv3_resnet50(pretrained=False, aux_loss=False)
    model.classifier[-1] = torch.nn.Conv2d(
        model.classifier[-1].in_channels, 1, kernel_size=model.classifier[-1].kernel_size
    )
    if device.type == "cuda":
        model = torch.nn.DataParallel(model)
    model.to(device)

    checkpoint = torch.load(weights, map_location=device, weights_only=False)
    state_dict = checkpoint["state_dict"]
    model_keys = list(model.state_dict().keys())
    state_keys = list(state_dict.keys())
    if state_keys[0].startswith("module.") and not model_keys[0].startswith("module."):
        state_dict = {key[len("module."):]: value for key, value in state_dict.items()}
    elif (not state_keys[0].startswith("module.")) and model_keys[0].startswith("module."):
        state_dict = {"module." + key: value for key, value in state_dict.items()}
    model.load_state_dict(state_dict)
    return model


def count_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters())


def pooled(inter, union):
    inter = np.asarray(inter, dtype=np.float64)
    union = np.asarray(union, dtype=np.float64)
    dice = 2 * inter.sum() / (union.sum() + inter.sum())
    iou = inter.sum() / union.sum()
    return float(dice), float(iou)


def main():
    data_dir = "/dkucc/group/courses/cs302-2627-s2/rl384/EchoNet-Dynamic"
    weights = "/dkucc/group/courses/cs302-2627-s2/rl384/dynamic/weights/deeplabv3_resnet50_random.pt"
    output_dir = os.path.join(os.path.dirname(__file__), "output", "baseline")
    os.makedirs(output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, flush=True)

    np.random.seed(0)
    torch.manual_seed(0)
    print("estimating mean/std from 128 train videos...", flush=True)
    mean, std = echonet.utils.get_mean_and_std(
        echonet.datasets.Echo(root=data_dir, split="train"),
        samples=128,
        batch_size=8,
        num_workers=0,
    )
    print("mean:", mean, "std:", std, flush=True)

    dataset = echonet.datasets.Echo(
        root=data_dir,
        split="val",
        target_type=["LargeFrame", "SmallFrame", "LargeTrace", "SmallTrace"],
        mean=mean,
        std=std,
    )
    print("val videos:", len(dataset), flush=True)
    loader = torch.utils.data.DataLoader(dataset, batch_size=8, num_workers=0)

    model = load_model(weights, device)
    parameters = count_parameters(model)
    print("parameters:", parameters, flush=True)
    print("weights loaded", flush=True)

    started = time.perf_counter()
    loss, large_inter, large_union, small_inter, small_union = echonet.utils.segmentation.run_epoch(
        model, loader, False, None, device
    )
    elapsed = time.perf_counter() - started

    large_dice, large_iou = pooled(large_inter, large_union)
    small_dice, small_iou = pooled(small_inter, small_union)
    overall_dice, overall_iou = pooled(
        np.concatenate((large_inter, small_inter)),
        np.concatenate((large_union, small_union)),
    )
    frames = len(dataset) * 2
    lines = [
        "split: val",
        "videos: {}".format(len(dataset)),
        "frames: {}".format(frames),
        "device: {}".format(device),
        "parameters: {}".format(parameters),
        "loss: {:.6f}".format(float(loss)),
        "dice_overall: {:.6f}".format(overall_dice),
        "dice_large: {:.6f}".format(large_dice),
        "dice_small: {:.6f}".format(small_dice),
        "iou_overall: {:.6f}".format(overall_iou),
        "iou_large: {:.6f}".format(large_iou),
        "iou_small: {:.6f}".format(small_iou),
        "seconds_total: {:.2f}".format(elapsed),
        "seconds_per_frame: {:.4f}".format(elapsed / frames),
        "threshold: logit > 0",
    ]
    report = "\n".join(lines)
    print(report, flush=True)
    with open(os.path.join(output_dir, "val_metrics.txt"), "w", encoding="utf-8") as handle:
        handle.write(report + "\n")

    with open(os.path.join(output_dir, "val_dice.csv"), "w", encoding="utf-8") as handle:
        handle.write("Filename,DiceOverall,DiceLarge,DiceSmall,IoUOverall,IoULarge,IoUSmall\n")
        for index, filename in enumerate(dataset.fnames):
            overall_inter = large_inter[index] + small_inter[index]
            overall_denom = large_union[index] + large_inter[index] + small_union[index] + small_inter[index]
            large_denom = large_union[index] + large_inter[index]
            small_denom = small_union[index] + small_inter[index]
            handle.write(
                "{},{:.6f},{:.6f},{:.6f},{:.6f},{:.6f},{:.6f}\n".format(
                    filename,
                    2 * overall_inter / overall_denom,
                    2 * large_inter[index] / large_denom,
                    2 * small_inter[index] / small_denom,
                    overall_inter / (large_union[index] + small_union[index]),
                    large_inter[index] / large_union[index],
                    small_inter[index] / small_union[index],
                )
            )
    print("wrote", output_dir, flush=True)


if __name__ == "__main__":
    main()
