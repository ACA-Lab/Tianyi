"""Evaluate 32-bit watermark recovery on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("watermark_anything",), required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/imagenetv2_watermark"
    )
    args = parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--watermark-anything",
            "-m",
            "evaluation.imagenetv2_watermark.score_MLU590",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
