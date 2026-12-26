"""Evaluate DA3-BASE relative depth on NYUv2 with MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("da3_base",), required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/da3-base-mlu590"
    )
    args = parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--da3",
            "-c",
            "from evaluation.nyuv2_relative_depth.score import main; "
            "from tianyi.platforms.MLU_590.da3_base.infer import load_model; main(load_model)",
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
