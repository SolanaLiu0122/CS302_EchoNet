"""Fine-tune the official checkpoint with BCE, soft Dice, and a boundary term.

The boundary term is the mean of the signed distance to the human contour
times the predicted probability. Distance is negative inside the contour and
positive outside, then divided by its largest absolute value in that frame.
One epoch, learning rate 1e-5, starting from the released weights.
The test set is not used.
"""

import os
import time

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

import echonet
from val_baseline import count_parameters, load_model, pooled


DATA_DIR = "/dkucc/group/courses/cs302-2627-s2/rl384/EchoNet-Dynamic"
WEIGHTS = "/dkucc/group/courses/cs302-2627-s2/rl384/dynamic/weights/deeplabv3_resnet50_random.pt"
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output", "boundary_finetune")
EPOCHS = 1
LEARNING_RATE = 1e-5
BATCH_SIZE = 20
NUM_WORKERS = 4
SEED = 0


def signed_distance(target):
    """Negative inside the contour, positive outside, scaled to [-1, 1] per frame."""
    masks = target.detach().cpu().numpy() > 0.5
    distances = np.empty(masks.shape, dtype=np.float32)
    for index, mask in enumerate(masks):
        phi = distance_transform_edt(~mask) - distance_transform_edt(mask)
        scale = float(np.max(np.abs(phi)))
        if scale > 0:
            phi = phi / scale
        distances[index] = phi
    return torch.from_numpy(distances).to(target.device)


def frame_losses(logits, target):
    """BCE, soft Dice, and boundary loss for one phase.

    logits and target have shape (batch, height, width).
    """
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="mean")
    probs = torch.sigmoid(logits)
    intersection = (probs * target).sum(dim=(1, 2))
    denominator = probs.sum(dim=(1, 2)) + target.sum(dim=(1, 2))
    dice = (2 * intersection + 1e-6) / (denominator + 1e-6)
    dice_loss = 1 - dice.mean()
    boundary = (signed_distance(target) * probs).mean()
    return bce, dice_loss, boundary, bce + dice_loss + boundary


def run_epoch(model, dataloader, train, optim, device):
    model.train(train)
    totals = {"bce": 0.0, "dice_loss": 0.0, "boundary": 0.0, "loss": 0.0}
    batches = 0
    large_inter = []
    large_union = []
    small_inter = []
    small_union = []

    with torch.set_grad_enabled(train):
        for (_, (large_frame, small_frame, large_trace, small_trace)) in dataloader:
            large_frame = large_frame.to(device)
            small_frame = small_frame.to(device)
            large_trace = large_trace.to(device)
            small_trace = small_trace.to(device)

            y_large = model(large_frame)["out"][:, 0]
            y_small = model(small_frame)["out"][:, 0]
            bce_large, dice_large, boundary_large, loss_large = frame_losses(y_large, large_trace)
            bce_small, dice_small, boundary_small, loss_small = frame_losses(y_small, small_trace)
            bce = (bce_large + bce_small) / 2
            dice_loss = (dice_large + dice_small) / 2
            boundary = (boundary_large + boundary_small) / 2
            loss = (loss_large + loss_small) / 2

            if train:
                optim.zero_grad()
                loss.backward()
                optim.step()

            totals["bce"] += float(bce.detach())
            totals["dice_loss"] += float(dice_loss.detach())
            totals["boundary"] += float(boundary.detach())
            totals["loss"] += float(loss.detach())
            batches += 1

            for logits, trace, inter_list, union_list in (
                (y_large, large_trace, large_inter, large_union),
                (y_small, small_trace, small_inter, small_union),
            ):
                prediction = logits.detach().cpu().numpy() > 0
                truth = trace.detach().cpu().numpy() > 0
                inter_list.extend(np.logical_and(prediction, truth).sum((1, 2)))
                union_list.extend(np.logical_or(prediction, truth).sum((1, 2)))

    for key in totals:
        totals[key] /= batches
    return (
        totals,
        np.array(large_inter),
        np.array(large_union),
        np.array(small_inter),
        np.array(small_union),
    )


def dice_scores(large_inter, large_union, small_inter, small_union):
    large_dice, _ = pooled(large_inter, large_union)
    small_dice, _ = pooled(small_inter, small_union)
    overall_dice, _ = pooled(
        np.concatenate((large_inter, small_inter)),
        np.concatenate((large_union, small_union)),
    )
    return overall_dice, large_dice, small_dice


def save_checkpoint(path, epoch, model, optim, best_dice, mean, std):
    torch.save(
        {
            "epoch": epoch,
            "state_dict": model.state_dict(),
            "optimizer": optim.state_dict(),
            "best_dice": best_dice,
            "mean": mean,
            "std": std,
        },
        path,
    )


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, flush=True)
    if device.type != "cuda":
        raise RuntimeError("This fine-tune is meant to run on the GPU node.")

    np.random.seed(SEED)
    torch.manual_seed(SEED)

    print("estimating mean/std from 128 train videos...", flush=True)
    mean, std = echonet.utils.get_mean_and_std(
        echonet.datasets.Echo(root=DATA_DIR, split="train"),
        samples=128,
        batch_size=8,
        num_workers=0,
    )
    print("mean:", mean, "std:", std, flush=True)
    np.save(os.path.join(OUTPUT_DIR, "mean.npy"), mean)
    np.save(os.path.join(OUTPUT_DIR, "std.npy"), std)

    kwargs = {
        "target_type": ["LargeFrame", "SmallFrame", "LargeTrace", "SmallTrace"],
        "mean": mean,
        "std": std,
    }
    train_set = echonet.datasets.Echo(root=DATA_DIR, split="train", **kwargs)
    val_set = echonet.datasets.Echo(root=DATA_DIR, split="val", **kwargs)
    print("train videos:", len(train_set), "val videos:", len(val_set), flush=True)

    train_loader = torch.utils.data.DataLoader(
        train_set,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        shuffle=True,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = torch.utils.data.DataLoader(
        val_set,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        shuffle=False,
        pin_memory=True,
    )

    model = load_model(WEIGHTS, device)
    print("parameters:", count_parameters(model), flush=True)
    optim = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=0.9, weight_decay=0)

    start_epoch = 0
    best_dice = -1.0
    checkpoint_path = os.path.join(OUTPUT_DIR, "checkpoint.pt")
    if os.path.isfile(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["state_dict"])
        optim.load_state_dict(checkpoint["optimizer"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_dice = float(checkpoint["best_dice"])
        print("resuming from epoch {}".format(start_epoch), flush=True)

    log_path = os.path.join(OUTPUT_DIR, "log.csv")
    if start_epoch == 0 or not os.path.isfile(log_path):
        with open(log_path, "w", encoding="utf-8") as handle:
            handle.write("epoch,phase,bce,dice_loss,boundary,loss,dice_overall,dice_large,dice_small,seconds\n")

    for epoch in range(start_epoch, EPOCHS):
        print("Epoch #{}".format(epoch), flush=True)
        for phase, loader in (("train", train_loader), ("val", val_loader)):
            started = time.perf_counter()
            totals, large_inter, large_union, small_inter, small_union = run_epoch(
                model, loader, phase == "train", optim, device
            )
            elapsed = time.perf_counter() - started
            overall_dice, large_dice, small_dice = dice_scores(
                large_inter, large_union, small_inter, small_union
            )
            line = "{},{},{:.6f},{:.6f},{:.6f},{:.6f},{:.6f},{:.6f},{:.6f},{:.2f}".format(
                epoch,
                phase,
                totals["bce"],
                totals["dice_loss"],
                totals["boundary"],
                totals["loss"],
                overall_dice,
                large_dice,
                small_dice,
                elapsed,
            )
            print(line, flush=True)
            with open(log_path, "a", encoding="utf-8") as handle:
                handle.write(line + "\n")

            if phase == "val":
                if overall_dice > best_dice:
                    best_dice = overall_dice
                    save_checkpoint(
                        os.path.join(OUTPUT_DIR, "best.pt"),
                        epoch,
                        model,
                        optim,
                        best_dice,
                        mean,
                        std,
                    )
                    print("new best val dice {:.6f}".format(best_dice), flush=True)
                save_checkpoint(checkpoint_path, epoch, model, optim, best_dice, mean, std)

    print("best val dice at logit > 0: {:.6f}".format(best_dice), flush=True)
    print("wrote", OUTPUT_DIR, flush=True)


if __name__ == "__main__":
    main()
