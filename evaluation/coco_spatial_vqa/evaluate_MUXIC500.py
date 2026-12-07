"""Evaluate COCO spatial question answering on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.text_benchmark import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("qwen25_vl_7b_awq",), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "coco_spatial_vqa"
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.coco_spatial_vqa.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
            "--c500",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_MUXI_PYTHONPATH": ("/opt/tianyi/autoawq:/opt/tianyi/lm-eval"),
        },
        check=True,
    )


if __name__ == "__main__":
    main()
