import argparse
import json
import random
import subprocess
from pathlib import Path

import numpy as np
import torch
from eval_mc_bench import Drag
from huggingface_hub import hf_hub_download
from PIL import Image

REPO = "HiDream-ai/MotionPro"
REVISION = "8cbd7601e22b9468a000ce75eb5f60dbb29e77d1"
FRAMES = 16
FPS = 8
MOTION_BUCKET = 17
PANEL_NAME = "sampled_video-motion_bucket_id_17-id_frame.mp4"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_model(seed, *, device="cuda:0"):
    checkpoint = hf_hub_download(REPO, "MotionPro-gs_16k.pt", revision=REVISION)
    config = Path("/opt/tianyi/motionpro/vtdm/motionpro_net.py")
    set_seed(seed)
    return Drag(device, checkpoint, str(config), FRAMES)


def generate(
    model, image, mask, trajectories, output_dir, seed, augmentation_noise=None
):
    with Image.open(image) as source:
        size = source.size
    tracks = json.loads(trajectories.read_text())["traj_key_points"]
    set_seed(seed)
    model.augmentation_noise = augmentation_noise
    model.run(
        str(image),
        tracks,
        1,
        MOTION_BUCKET,
        str(mask),
        size,
        output_dir=str(output_dir),
    )


def encode_clip(frames, output):
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            str(FPS),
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


def main(*, reuse_augmentation=False, device="cuda:0"):
    parser = argparse.ArgumentParser(description="Animate an image with MotionPro.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--mask", type=Path, required=True)
    parser.add_argument("--trajectories", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    if reuse_augmentation:
        parser.add_argument(
            "--augmentation-noise", type=Path, help="A100 augmentation tensor (.npy)"
        )
    args = parser.parse_args()

    model = load_model(args.seed, device=device)
    noise = (
        torch.from_numpy(np.load(args.augmentation_noise))
        if reuse_augmentation and args.augmentation_noise
        else None
    )
    generate(
        model,
        args.image,
        args.mask,
        args.trajectories,
        args.output_dir,
        args.seed,
        noise,
    )
    encode_clip(args.output_dir / "pngs", args.output_dir / "motionpro.mp4")


if __name__ == "__main__":
    main()
