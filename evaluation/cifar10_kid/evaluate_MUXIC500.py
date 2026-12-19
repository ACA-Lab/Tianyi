"""Evaluate generated CIFAR-10 images on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.clean_fid.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=("ddpm_ema_cifar10", "r3gan_cifar10"),
        default="ddpm_ema_cifar10",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    output = args.output_dir or ROOT / "outputs" / args.model / "cifar10_kid_muxic500"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh",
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
        "/opt/tianyi/clean-fid:/opt/tianyi/wam"
        if args.model == "r3gan_cifar10"
        else "/opt/tianyi/hairfastgan/deps:/opt/tianyi/michelangelo/deps:"
        "/opt/tianyi/clean-fid:/opt/tianyi/wam"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.cifar10_kid._score",
            Path("tianyi/models") / args.model / "config.json",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
