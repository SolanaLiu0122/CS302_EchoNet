"""Side-by-side masks at threshold 0 and -0.5 for a few validation examples."""

import os

import cv2
import numpy as np
import torch

import echonet
from smoke_test import unnormalize
from val_baseline import load_model


CASES = [
    ("0X374099556945A9EA.avi", 2, "Too small", ("ES",)),
    ("0X20586B1BD35F38C9.avi", 9, "Too small", ("ED",)),
    ("0X4563D5F18EF850.avi", 5, "Too small", ("ED", "ES")),
    ("0X52832AF3B2EE7826.avi", 1, "Wrong place", ("ED", "ES")),
]


def paint(frame, logit, trace, mean, std, threshold):
    image = unnormalize(frame, mean, std)
    prediction = logit > threshold
    truth = trace > 0
    image[prediction] = (0.55 * image[prediction] + 0.45 * np.array([30, 120, 255])).astype(np.uint8)
    truth_u8 = truth.astype(np.uint8)
    eroded = cv2.erode(truth_u8, np.ones((3, 3), np.uint8))
    image[(truth_u8 == 1) & (eroded == 0)] = (0, 220, 0)
    inter = np.logical_and(prediction, truth).sum()
    union = np.logical_or(prediction, truth).sum()
    dice = 2 * inter / (union + inter)
    return image, float(dice)


def labeled(image, title, scale=4):
    big = cv2.resize(image, (112 * scale, 112 * scale), interpolation=cv2.INTER_NEAREST)
    bar = np.full((44, big.shape[1], 3), 255, np.uint8)
    canvas = np.vstack([bar, big])
    drawn = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
    cv2.putText(drawn, title, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    return drawn


def main():
    data_dir = "/dkucc/group/courses/cs302-2627-s2/rl384/EchoNet-Dynamic"
    weights = "/dkucc/group/courses/cs302-2627-s2/rl384/dynamic/weights/deeplabv3_resnet50_random.pt"
    output_dir = os.path.join(os.path.dirname(__file__), "output", "baseline", "compare")
    os.makedirs(output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    np.random.seed(0)
    torch.manual_seed(0)
    mean, std = echonet.utils.get_mean_and_std(
        echonet.datasets.Echo(root=data_dir, split="train"),
        samples=128,
        batch_size=8,
        num_workers=0,
    )
    dataset = echonet.datasets.Echo(
        root=data_dir,
        split="val",
        target_type=["LargeFrame", "SmallFrame", "LargeTrace", "SmallTrace"],
        mean=mean,
        std=std,
    )
    index_by_name = {name: index for index, name in enumerate(dataset.fnames)}
    model = load_model(weights, device)
    model.eval()

    notes = ["Comparison figures. Blue is the prediction. Green is the human contour.", ""]
    with torch.no_grad():
        for filename, rank, error_type, phases in CASES:
            item = dataset[index_by_name[filename]]
            _, (large_frame, small_frame, large_trace, small_trace) = item
            batch = torch.as_tensor(np.stack([large_frame, small_frame])).to(device)
            logits = model(batch)["out"][:, 0].detach().cpu().numpy()
            frames = {
                "ED": (large_frame, logits[0], large_trace),
                "ES": (small_frame, logits[1], small_trace),
            }
            rows = []
            notes.append("Rank {:02d}  {}  {}".format(rank, error_type, filename))
            for phase in phases:
                frame, logit, trace = frames[phase]
                left, dice0 = paint(frame, logit, trace, mean, std, 0)
                right, dice_low = paint(frame, logit, trace, mean, std, -0.5)
                left = labeled(left, "{}  threshold 0   Dice {:.3f}".format(phase, dice0))
                right = labeled(right, "{}  threshold -0.5   Dice {:.3f}".format(phase, dice_low))
                gap = np.full((left.shape[0], 12, 3), 255, np.uint8)
                rows.append(np.hstack([left, gap, right]))
                notes.append("  {}  Dice 0 = {:.3f}    Dice -0.5 = {:.3f}    change {:+.3f}".format(
                    phase, dice0, dice_low, dice_low - dice0
                ))
            if len(rows) == 1:
                figure = rows[0]
            else:
                gap = np.full((12, rows[0].shape[1], 3), 255, np.uint8)
                figure = np.vstack([rows[0], gap, rows[1]])
            phase_tag = "-".join(phases)
            path = os.path.join(output_dir, "{:02d}_{}_{}.png".format(rank, phase_tag, error_type.replace(" ", "_")))
            cv2.imwrite(path, figure)
            notes.append("  image: {}".format(os.path.basename(path)))
            notes.append("")
            print("saved", path, flush=True)

    notes.append("These frames are validation examples chosen before the test run.")
    notes.append("They illustrate the error types. They are not the test-set score.")
    note_path = os.path.join(output_dir, "compare_notes.txt")
    with open(note_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(notes) + "\n")
    print("wrote", note_path, flush=True)


if __name__ == "__main__":
    main()
