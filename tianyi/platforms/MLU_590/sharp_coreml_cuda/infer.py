"""Export a Gaussian scene from an RGB image with calibrated focal length."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sharp.utils.gaussians import save_ply

from tianyi.models.apple_sharp.infer import load_model, predict
from tianyi.platforms.MLU_590.precision import set_precision

DEVICE = torch.device("mlu:0")


def reconstruct(image, focal, seed):
    set_precision()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.mlu.manual_seed_all(seed)
    with Image.open(image) as source:
        pixels = np.array(source.convert("RGB"))
    gaussians = predict(load_model(DEVICE), pixels, focal)
    height, width = pixels.shape[:2]
    return gaussians, (width, height)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--focal-pixels", type=float, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    gaussians, size = reconstruct(args.image, args.focal_pixels, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_ply(gaussians, args.focal_pixels, size, args.output)


if __name__ == "__main__":
    main()
