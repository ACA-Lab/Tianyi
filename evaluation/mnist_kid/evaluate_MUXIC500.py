"""Evaluate DDPM MNIST on MetaX C500 with the shared MNIST classifier."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.mnist_kid.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classifier", type=Path, required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/ddpm_mnist/kid100_muxic500"
    )
    args = parser.parse_args()

    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500/ddpm_mnist/run.sh",
            "--seed",
            "42",
            "--count",
            "100",
            "--output-dir",
            "/outputs/images",
        ],
        env=env,
        check=True,
    )
    classifier = args.classifier.resolve()
    env["TIANYI_ASSET_DIR"] = str(classifier.parent)
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.mnist_kid.score",
            "--images",
            "/outputs/images",
            "--count",
            "100",
            "--output-dir",
            "/outputs",
            "--classifier",
            f"/assets/{classifier.name}",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
