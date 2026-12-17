"""Evaluate COCO spatial questions on one MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["qwen25_vl_7b_awq"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (
        args.output_dir or ROOT / "outputs" / args.model / "coco_spatial_vqa-mlu590"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--qwen25-vl-awq",
            "-m",
            "evaluation.coco_spatial_vqa.score_MLU590",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
