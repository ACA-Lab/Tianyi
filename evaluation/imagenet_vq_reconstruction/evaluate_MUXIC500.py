"""Evaluate ImageNet VQGAN reconstruction on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.imagenet_vq_reconstruction.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/vqgan_imagenet_f16_16384/imagenet_vq_reconstruction",
    )
    args = parser.parse_args()
    runner = ROOT / "scripts/run_muxic500.sh"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    subprocess.run(
        [
            runner,
            "-c",
            "from evaluation.imagenet_vq_reconstruction.generate import main; "
            "main(model_package='tianyi.platforms.MUXI_C500')",
            "--model",
            "vqgan_imagenet_f16_16384",
        ],
        env={
            **env,
            "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/dalle-jax/deps:/opt/tianyi/benchmark-data",
        },
        check=True,
    )
    subprocess.run(
        [runner, "--cpu", "-m", "evaluation.imagenet_vq_reconstruction.score"],
        env={**env, "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/clean-fid"},
        check=True,
    )


if __name__ == "__main__":
    main()
