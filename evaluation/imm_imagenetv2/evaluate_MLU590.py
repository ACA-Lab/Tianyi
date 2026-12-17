"""Evaluate Luma IMM on the 100 ImageNetV2 classes used on A100."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["luma_imm"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or Path("outputs") / args.model / "imm_imagenetv2_mlu590"
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--imm",
            "-m",
            "evaluation.imm_imagenetv2.run_MLU590",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
