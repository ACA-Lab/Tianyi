"""Evaluate EMA DDPM CIFAR-10 samples on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.clean_fid.evaluate import ROOT

MODEL = "ddpm_ema_cifar10"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / MODEL / "cifar10_kid_muxic500",
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500" / MODEL / "run.sh",
                "--seed",
                "42",
                "--count",
                "100",
                "--output-dir",
                "/outputs/generated",
            ],
            env=env,
            check=True,
        )
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/hairfastgan/deps:/opt/tianyi/michelangelo/deps:"
        "/opt/tianyi/clean-fid:/opt/tianyi/wam"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.cifar10_kid._score",
            Path("tianyi/models") / MODEL / "config.json",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
