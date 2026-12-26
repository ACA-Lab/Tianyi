"""Calculate Inception Score from 100 generated 64×64 images."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.models import Inception_V3_Weights, inception_v3


def split_scores(probabilities):
    scores = []
    for split in np.split(probabilities, 10):
        marginal = split.mean(axis=0, keepdims=True)
        kl = np.sum(split * (np.log(split + 1e-16) - np.log(marginal + 1e-16)), axis=1)
        scores.append(float(np.exp(kl.mean())))
    return scores


def read_image(path, preprocess):
    with Image.open(path) as source:
        image = source.convert("RGB")
    if image.size != (64, 64) or np.asarray(image).std() <= 5:
        raise ValueError(f"Invalid 64×64 sample: {path}")
    return preprocess(image)


@torch.inference_mode()
def score(paths, device="cuda:0"):
    weights = Inception_V3_Weights.IMAGENET1K_V1
    model = inception_v3(weights=weights).to(device).eval()
    preprocess = weights.transforms()
    probabilities = []
    for start in range(0, len(paths), 16):
        images = [read_image(path, preprocess) for path in paths[start : start + 16]]
        logits = model(torch.stack(images).to(device))
        probabilities.append(logits.softmax(dim=1).cpu().numpy())
    scores = split_scores(np.concatenate(probabilities))
    return {
        "sample_count": len(paths),
        "inception_score_mean": float(np.mean(scores)),
        "inception_score_std": float(np.std(scores, ddof=1)),
        "split_scores": scores,
    }


def main(device="cuda:0"):
    output = Path("/outputs")
    images = [
        output / "generated" / str(shard) / f"{index:04d}.png"
        for shard in range(2)
        for index in range(50)
    ]
    metrics = json.dumps(score(images, device), indent=2)
    (output / "metrics.json").write_text(metrics + "\n")
    print(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    args = parser.parse_args()
    main(args.device)
