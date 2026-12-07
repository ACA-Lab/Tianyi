"""Evaluate MetaX C500 super-resolution on DIV2K validation images."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        choices=(
            "swin2sr_classical_x2",
            "swin2sr_lightweight_x2",
            "swin2sr_realworld_x4",
        ),
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = args.output_dir or ROOT / "outputs" / args.model / "div2k-sr-muxic500"
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.div2k_sr.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
