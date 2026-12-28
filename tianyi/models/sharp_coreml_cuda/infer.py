"""Generate a Gaussian PLY with the CUDA companion for SHARP CoreML."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sharp.utils.gaussians import save_ply

from tianyi.models.apple_sharp.infer import DEVICE, load_model, predict


def main(*, device=DEVICE, predict_image=predict):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--focal-pixels", type=float, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    with Image.open(args.image) as image:
        pixels = np.array(image.convert("RGB"))
    gaussians = predict_image(load_model(device), pixels, args.focal_pixels)
    height, width = pixels.shape[:2]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_ply(gaussians, args.focal_pixels, (width, height), args.output)


if __name__ == "__main__":
    main()
