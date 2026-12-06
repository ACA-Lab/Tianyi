"""Evaluate ImageNet VQGAN reconstruction on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("vqgan_imagenet_f16_16384",), required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/imagenet_vq")
    args = parser.parse_args()
    launcher = ROOT / "scripts/run_mlu590.sh"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    subprocess.run(
        [
            launcher,
            "--vqgan-imagenet",
            "-c",
            "from evaluation.imagenet_vq_reconstruction.generate import main; "
            "main(model_package='tianyi.platforms.MLU_590')",
            "--model",
            args.model,
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            launcher,
            "--clean-fid-cpu",
            "-m",
            "evaluation.imagenet_vq_reconstruction.score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
