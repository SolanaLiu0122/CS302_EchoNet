"""Draw the 20 lowest-Dice validation videos."""

import csv
import os

import cv2
import numpy as np
import torch

import echonet
from smoke_test import unnormalize
from val_baseline import load_model


def main():
    data_dir = "/dkucc/group/courses/cs302-2627-s2/rl384/EchoNet-Dynamic"
    weights = "/dkucc/group/courses/cs302-2627-s2/rl384/dynamic/weights/deeplabv3_resnet50_random.pt"
    list_path = os.path.join(os.path.dirname(__file__), "output", "baseline", "val_worst20.csv")
    output_dir = os.path.join(os.path.dirname(__file__), "output", "baseline", "worst")
    os.makedirs(output_dir, exist_ok=True)

    with open(list_path, encoding="utf-8") as handle:
        worst = list(csv.DictReader(handle))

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

    with torch.no_grad():
        for rank, row in enumerate(worst, start=1):
            item = dataset[index_by_name[row["Filename"]]]
            _, (large_frame, small_frame, large_trace, small_trace) = item
            batch = torch.as_tensor(np.stack([large_frame, small_frame])).to(device)
            logits = model(batch)["out"][:, 0].detach().cpu().numpy()
            stem = os.path.splitext(row["Filename"])[0]
            for phase, frame, logit, trace in (
                ("ED", large_frame, logits[0], large_trace),
                ("ES", small_frame, logits[1], small_trace),
            ):
                image = unnormalize(frame, mean, std)
                prediction = logit > 0
                image[prediction] = (
                    0.55 * image[prediction] + 0.45 * np.array([30, 120, 255])
                ).astype(np.uint8)
                truth = (trace > 0).astype(np.uint8)
                eroded = cv2.erode(truth, np.ones((3, 3), np.uint8))
                image[(truth == 1) & (eroded == 0)] = (0, 220, 0)
                path = os.path.join(output_dir, "{:02d}_{}_{}.png".format(rank, stem, phase))
                cv2.imwrite(path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            print("saved", rank, stem, flush=True)
    print("images saved to", output_dir, flush=True)


if __name__ == "__main__":
    main()
