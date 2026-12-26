"""Evaluate ImageNet VQGAN f16 16384 on 100 ImageNet validation images."""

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
        default=ROOT
        / "outputs/vqgan_imagenet_f16_16384/imagenet_vq_reconstruction-ascend910b",
    )
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_ASCEND_PYTHONPATH": "/opt/parquet19",
    }
    runner = ["bash", ROOT / "scripts/run_ascend910b.sh", "-c"]
    generate = (
        "from evaluation.imagenet_vq_reconstruction.generate import main; "
        "main(model_package='tianyi.platforms.Ascend_910B')"
    )
    score = "from evaluation.imagenet_vq_reconstruction.score import main; main()"
    subprocess.run(
        [*runner, generate, "--model", "vqgan_imagenet_f16_16384"], env=env, check=True
    )
    subprocess.run([*runner, score], env=env, check=True)


if __name__ == "__main__":
    main()
