"""Run ImageNet VA-VAE reconstruction and scoring on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs" / "imagenet_vavae"
    )
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
    }

    stages = (
        ("generate", "/opt/tianyi/lightningdit:/opt/tianyi/benchmark-data"),
        ("score", "/opt/tianyi/clean-fid"),
    )
    for stage, pythonpath in stages:
        subprocess.run(
            [
                ROOT / "scripts/run_muxic500.sh",
                "-m",
                f"evaluation.imagenet_vavae.{stage}",
            ],
            env={**env, "TIANYI_MUXI_PYTHONPATH": pythonpath},
            check=True,
        )


if __name__ == "__main__":
    main()
