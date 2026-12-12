"""Official weights versus the fine-tuned weights, both at logit > -0.5.

Same four validation examples as the threshold comparison.
Blue is the prediction. Green is the human contour.
"""

import os

import cv2
import numpy as np
import torch

import echonet
from draw_compare import CASES, labeled, paint
from val_baseline import load_model


THRESHOLD = -0.5
DATA_DIR = "/dkucc/group/courses/cs302-2627-s2/rl384/EchoNet-Dynamic"
OFFICIAL = "/dkucc/group/courses/cs302-2627-s2/rl384/dynamic/weights/deeplabv3_resnet50_random.pt"
FINETUNED = os.path.join(os.path.dirname(__file__), "output", "dice_finetune", "best.pt")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output", "dice_finetune", "compare")


def logits_for(model, large_frame, small_frame, device):
    batch = torch.as_tensor(np.stack([large_frame, small_frame])).to(device)
    return model(batch)["out"][:, 0].detach().cpu().numpy()


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, flush=True)
    mean = np.load(os.path.join(os.path.dirname(FINETUNED), "mean.npy"))
    std = np.load(os.path.join(os.path.dirname(FINETUNED), "std.npy"))
    dataset = echonet.datasets.Echo(
        root=DATA_DIR,
        split="val",
        target_type=["LargeFrame", "SmallFrame", "LargeTrace", "SmallTrace"],
        mean=mean,
        std=std,
    )
    index_by_name = {name: index for index, name in enumerate(dataset.fnames)}
    official = load_model(OFFICIAL, device)
    finetuned = load_model(FINETUNED, device)
    official.eval()
    finetuned.eval()

    notes = [
        "Comparison figures. Blue is the prediction. Green is the human contour.",
        "Left: official weights, logit > -0.5.",
        "Right: fine-tuned weights (epoch 1), logit > -0.5.",
        "The threshold is the same on both sides, so the picture shows the weight change.",
        "",
    ]
    with torch.no_grad():
        for filename, rank, error_type, phases in CASES:
            _, (large_frame, small_frame, large_trace, small_trace) = dataset[index_by_name[filename]]
            official_logits = logits_for(official, large_frame, small_frame, device)
            finetuned_logits = logits_for(finetuned, large_frame, small_frame, device)
            frames = {
                "ED": (large_frame, official_logits[0], finetuned_logits[0], large_trace),
                "ES": (small_frame, official_logits[1], finetuned_logits[1], small_trace),
            }
            rows = []
            notes.append("Rank {:02d}  {}  {}".format(rank, error_type, filename))
            for phase in phases:
                frame, official_logit, finetuned_logit, trace = frames[phase]
                left, dice_official = paint(frame, official_logit, trace, mean, std, THRESHOLD)
                right, dice_finetuned = paint(frame, finetuned_logit, trace, mean, std, THRESHOLD)
                left = labeled(left, "{}  official -0.5   Dice {:.3f}".format(phase, dice_official))
                right = labeled(right, "{}  fine-tune -0.5   Dice {:.3f}".format(phase, dice_finetuned))
                gap = np.full((left.shape[0], 12, 3), 255, np.uint8)
                rows.append(np.hstack([left, gap, right]))
                notes.append(
                    "  {}  Dice official = {:.3f}    Dice fine-tune = {:.3f}    change {:+.3f}".format(
                        phase, dice_official, dice_finetuned, dice_finetuned - dice_official
                    )
                )
            if len(rows) == 1:
                figure = rows[0]
            else:
                gap = np.full((12, rows[0].shape[1], 3), 255, np.uint8)
                figure = np.vstack([rows[0], gap, rows[1]])
            phase_tag = "-".join(phases)
            path = os.path.join(OUTPUT_DIR, "{:02d}_{}_{}.png".format(rank, phase_tag, error_type.replace(" ", "_")))
            cv2.imwrite(path, figure)
            notes.append("  image: {}".format(os.path.basename(path)))
            notes.append("")
            print("saved", path, flush=True)

    notes.append("These frames are validation examples chosen before the test run.")
    notes.append("They illustrate the error types. They are not the test-set score.")
    note_path = os.path.join(OUTPUT_DIR, "compare_notes.txt")
    with open(note_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(notes) + "\n")
    print("wrote", note_path, flush=True)


if __name__ == "__main__":
    main()
