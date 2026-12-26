"""Reconstruct and score the 100 ImageNet VA-VAE validation inputs."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("vavae_imagenet256",), required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/imagenet_vavae"
    )
    args = parser.parse_args()
    command = [ROOT / "scripts/run_mlu590.sh", "--vavae", "-c"]
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    subprocess.run(
        [
            *command,
            "from evaluation.imagenet_vavae.generate import main; "
            "from tianyi.platforms.MLU_590.vavae_imagenet256.infer import load_model; "
            "main(load_model, device='mlu')",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            *command,
            "from evaluation.imagenet_vavae.score import main; main(device='cpu')",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
