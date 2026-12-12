"""Smoke test: official DeepLabv3 weights on the first 8 test videos."""

import os

import cv2
import numpy as np
import torch
import torchvision

import echonet


def main():
    data_dir = "/dkucc/group/courses/cs302-2627-s2/rl384/EchoNet-Dynamic"
    weights = "/dkucc/group/courses/cs302-2627-s2/rl384/dynamic/weights/deeplabv3_resnet50_random.pt"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, flush=True)

    np.random.seed(0)
    torch.manual_seed(0)
    print("estimating mean/std from 8 train videos...", flush=True)
    mean, std = echonet.utils.get_mean_and_std(
        echonet.datasets.Echo(root=data_dir, split="train"),
        samples=8,
        batch_size=2,
        num_workers=0,
    )
    print("mean:", mean, "std:", std, flush=True)

    base = echonet.datasets.Echo(
        root=data_dir,
        split="test",
        target_type=["LargeFrame", "SmallFrame", "LargeTrace", "SmallTrace"],
        mean=mean,
        std=std,
    )
    print("using", base.fnames[:8], flush=True)

    dataset = torch.utils.data.Subset(base, list(range(8)))
    loader = torch.utils.data.DataLoader(dataset, batch_size=2, num_workers=0)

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

    checkpoint = torch.load(weights, map_location=device)
    state_dict = checkpoint["state_dict"]
    model_keys = list(model.state_dict().keys())
    state_keys = list(state_dict.keys())
    if state_keys[0].startswith("module.") and not model_keys[0].startswith("module."):
        state_dict = {key[len("module."):]: value for key, value in state_dict.items()}
    elif (not state_keys[0].startswith("module.")) and model_keys[0].startswith("module."):
        state_dict = {"module." + key: value for key, value in state_dict.items()}
    model.load_state_dict(state_dict)
    print("weights loaded", flush=True)

    loss, large_inter, large_union, small_inter, small_union = echonet.utils.segmentation.run_epoch(
        model, loader, False, None, device
    )
    inter = np.concatenate((large_inter, small_inter))
    union = np.concatenate((large_union, small_union))
    print("SMOKE loss", float(loss), flush=True)
    print("SMOKE dice_overall", float(echonet.utils.dice_similarity_coefficient(inter, union)), flush=True)
    print("SMOKE dice_large", float(echonet.utils.dice_similarity_coefficient(large_inter, large_union)), flush=True)
    print("SMOKE dice_small", float(echonet.utils.dice_similarity_coefficient(small_inter, small_union)), flush=True)
    for i in range(8):
        overall = 2 * (large_inter[i] + small_inter[i]) / (
            large_union[i] + large_inter[i] + small_union[i] + small_inter[i]
        )
        print("VIDEO", base.fnames[i], "dice", round(float(overall), 4), flush=True)

    output_dir = os.path.join(os.path.dirname(__file__), "output", "smoke")
    save_overlays(model, dataset, mean, std, device, output_dir)
    print("images saved to", output_dir, flush=True)


def unnormalize(frame, mean, std):
    """Turn a normalized CHW frame back into an RGB uint8 image."""
    image = frame * std.reshape(3, 1, 1) + mean.reshape(3, 1, 1)
    image = np.clip(image, 0, 255).astype(np.uint8)
    return np.transpose(image, (1, 2, 0))


def save_overlays(model, dataset, mean, std, device, output_dir):
    """Save ED and ES frames with the predicted cavity and the human contour."""
    os.makedirs(output_dir, exist_ok=True)
    model.eval()
    with torch.no_grad():
        for index in range(len(dataset)):
            _, (large_frame, small_frame, large_trace, small_trace) = dataset[index]
            batch = torch.as_tensor(np.stack([large_frame, small_frame])).to(device)
            logits = model(batch)["out"][:, 0].detach().cpu().numpy()
            stem = os.path.splitext(dataset.dataset.fnames[dataset.indices[index]])[0]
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
                path = os.path.join(output_dir, "{}_{}.png".format(stem, phase))
                cv2.imwrite(path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            print("saved", stem, flush=True)


if __name__ == "__main__":
    main()