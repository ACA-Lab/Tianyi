"""Upscale a video with the FP16 SeedVR2 7B standalone pipeline."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from huggingface_hub import snapshot_download


def download_weights():
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    weights = snapshot_download(
        **config["source"], allow_patterns=[config["dit"], config["vae"]]
    )
    return weights, config["dit"]


ENTRY = "/opt/tianyi/seedvr2-comfy/inference_cli.py"


def video_args(video, output, *, resolution, seed):
    weights, dit = download_weights()
    return [
        video,
        "--model_dir",
        weights,
        "--dit_model",
        dit,
        "--output",
        output,
        "--output_format",
        "png",
        "--resolution",
        str(resolution),
        "--batch_size",
        "5",
        "--uniform_batch_size",
        "--seed",
        str(seed),
        "--dit_offload_device",
        "cpu",
        "--vae_offload_device",
        "cpu",
        "--tensor_offload_device",
        "cpu",
        "--vae_encode_tiled",
        "--vae_decode_tiled",
    ]


def upscale_video(video, output, *, resolution, seed):
    subprocess.run(
        [
            sys.executable,
            ENTRY,
            *video_args(video, output, resolution=resolution, seed=seed),
        ],
        check=True,
    )
    return output / video.stem


def main(upscale=upscale_video):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=720, help="Output short side")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    upscale(args.video, args.output_dir, resolution=args.resolution, seed=args.seed)


if __name__ == "__main__":
    main()
