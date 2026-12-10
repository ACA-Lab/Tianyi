"""Animate an image using a motion mask and point trajectories on MLU590."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch_mlu  # noqa: F401

from tianyi.models.motionpro import infer
from tianyi.platforms.MLU_590.precision import set_precision


def seed_motion(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.mlu.manual_seed_all(seed)


def load_model(seed):
    from eval_mc_bench import Drag
    from huggingface_hub import hf_hub_download

    set_precision()
    checkpoint = hf_hub_download(
        infer.REPO, "MotionPro-gs_16k.pt", revision=infer.REVISION
    )
    seed_motion(seed)
    return Drag(
        "mlu:0", checkpoint, "/opt/tianyi/motionpro/vtdm/motionpro_net.py", infer.FRAMES
    )


def generate(model, image, mask, trajectories, output, seed):
    from PIL import Image

    with Image.open(image) as source:
        size = source.size
    tracks = json.loads(trajectories.read_text())["traj_key_points"]
    seed_motion(seed)
    model.run(
        str(image),
        tracks,
        1,
        infer.MOTION_BUCKET,
        str(mask),
        size,
        output_dir=str(output),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--mask", type=Path, required=True)
    parser.add_argument("--trajectories", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    model = load_model(args.seed)
    generate(
        model, args.image, args.mask, args.trajectories, args.output_dir, args.seed
    )
    encode_clip(args.output_dir / "pngs", args.output_dir / "motionpro.mp4")


def encode_clip(frames, output):
    import subprocess

    from imageio_ffmpeg import get_ffmpeg_exe

    subprocess.run(
        [
            get_ffmpeg_exe(),
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            str(infer.FPS),
            "-i",
            str(frames / "frame_%03d.png"),
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "10",
            "-pix_fmt",
            "yuv420p",
            str(output),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
