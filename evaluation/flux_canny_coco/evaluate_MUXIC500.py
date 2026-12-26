"""Evaluate FLUX.1 Canny edge agreement on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.text_benchmark import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("flux_1_canny_dev",), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (
        args.output_dir or ROOT / "outputs" / args.model / "flux_canny_coco_muxic500"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.flux_canny_coco.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_MUXI_PYTHONPATH": (
                "/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.36:"
                "/opt/tianyi/transformers-4.51:"
                "/opt/tianyi/lcm-sdxl:/opt/tianyi/ati"
            ),
        },
        check=True,
    )


if __name__ == "__main__":
    main()
