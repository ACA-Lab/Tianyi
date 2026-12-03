"""Upscale REDS-style still images with the SeedVR2 7B standalone pipeline."""

import argparse
import subprocess
import sys
from pathlib import Path

from tianyi.models.seedvr2_comfy.infer import download_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    weights, dit = download_weights()
    subprocess.run(
        [
            sys.executable,
            "/opt/tianyi/seedvr2-comfy/inference_cli.py",
            args.input,
            "--model_dir",
            weights,
            "--dit_model",
            dit,
            "--output",
            args.output_dir,
            "--output_format",
            "png",
            "--resolution",
            "720",
            "--max_resolution",
            "1280",
            "--batch_size",
            "1",
            "--cuda_device",
            "0",
            "--attention_mode",
            "sdpa",
            "--seed",
            str(args.seed),
            "--cache_dit",
            "--cache_vae",
            "--dit_offload_device",
            "cpu",
            "--vae_offload_device",
            "cpu",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
