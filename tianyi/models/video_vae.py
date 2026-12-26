"""Read and write the nine-frame RGB clips used in video VAE reconstruction."""

import argparse
from itertools import islice
from pathlib import Path

import imageio.v2 as iio
import numpy as np
import torch
from PIL import Image


def read_clip(path, size):
    reader = iio.get_reader(str(path), format="ffmpeg")
    try:
        frames = [
            np.asarray(
                Image.fromarray(frame)
                .convert("RGB")
                .resize(size, Image.Resampling.LANCZOS)
            )
            for frame in islice(reader, 9)
        ]
    finally:
        reader.close()
    if len(frames) != 9:
        raise ValueError(f"Expected at least nine input frames in {path}")
    return np.stack(frames)


def save_clip(path, video):
    path.parent.mkdir(parents=True, exist_ok=True)
    iio.mimwrite(
        str(path),
        np.rint(video).astype(np.uint8),
        fps=16,
        codec="libx264",
        macro_block_size=1,
    )


def main(load_model, reconstruct, size, *, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    model = load_model()
    ref = read_clip(args.input, size)
    torch.manual_seed(args.seed)
    getattr(torch, device).manual_seed_all(args.seed)
    restored = reconstruct(model, ref)
    save_clip(args.output, restored)
