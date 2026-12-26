"""Evaluate VA-VAE ImageNet 256 on 100 ImageNet validation images."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/vavae_imagenet256/imagenet_vavae-ascend910b",
    )
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_ASCEND_PYTHONPATH": "/opt/tianyi/lightningdit",
    }
    runner = ["bash", ROOT / "scripts/run_ascend910b.sh", "-c"]
    generate = (
        "import torch; from evaluation.imagenet_vavae.generate import main; "
        "from tianyi.platforms.Ascend_910B.vavae_imagenet256.infer import load_model; "
        "main(load_model, torch.npu)"
    )
    score = "from evaluation.imagenet_vavae.score import main; main(device='cpu')"
    subprocess.run([*runner, generate], env=env, check=True)
    subprocess.run([*runner, score], env=env, check=True)


if __name__ == "__main__":
    main()
