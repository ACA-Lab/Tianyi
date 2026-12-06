"""Evaluate Swin2SR on the DIV2K validation split on MLU590."""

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

    output = args.output_dir or ROOT / "outputs" / args.model / "div2k-mlu590"
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--swin2sr",
            "-c",
            "from evaluation.div2k_sr.score import main; "
            "main(model_package='tianyi.platforms.MLU_590')",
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
