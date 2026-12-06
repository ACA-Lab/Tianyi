"""Restore still images with SeedVR2 7B on MLU590."""

import argparse
from pathlib import Path

from tianyi.models.seedvr2_comfy.infer import download_weights
from tianyi.platforms.MLU_590.seedvr2_comfy_runtime import run_cli


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    weights, dit = download_weights()
    run_cli(
        [
            str(args.input),
            "--model_dir",
            weights,
            "--dit_model",
            dit,
            "--output",
            str(args.output_dir),
            "--output_format",
            "png",
            "--resolution",
            "720",
            "--max_resolution",
            "1280",
            "--batch_size",
            "1",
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
            "--tensor_offload_device",
            "cpu",
        ]
    )


if __name__ == "__main__":
    main()
