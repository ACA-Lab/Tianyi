"""Evaluate MAXIM S-3 on 100 paired GoPro crops using MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("maxim_s3_gopro",), required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/gopro_deblur/maxim_s3_gopro"
    )
    args = parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--maxim",
            "-m",
            "evaluation.gopro_deblur.score_MLU590",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
