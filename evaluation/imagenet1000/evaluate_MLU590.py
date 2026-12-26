"""Evaluate the LightningDiT ImageNet class-balanced run on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("lightningdit_xl_64ep",), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "imagenet1000_mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    run = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    subprocess.run(
        [run, "--count", "1000", "--output-dir", "/outputs/generated"],
        check=True,
        env=env,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--imagenet1000",
            "-m",
            "evaluation.imagenet1000._score",
            "--device",
            "mlu",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
