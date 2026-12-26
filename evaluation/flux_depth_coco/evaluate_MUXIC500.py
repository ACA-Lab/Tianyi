"""Evaluate FLUX.1 Depth on ten COCO validation images using MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.text_benchmark import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["flux_1_depth_dev"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (
        args.output_dir or ROOT / "outputs" / args.model / "flux_depth_coco_muxic500"
    )
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_MUXI_PYTHONPATH": (
            "/opt/tianyi/image-gen-aux/src:/opt/tianyi/qwen-edit-sdpa:"
            "/opt/tianyi/diffusers-0.36:/opt/tianyi/accelerate-1.13:"
            "/opt/tianyi/transformers-4.51"
        ),
    }
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.flux_depth_coco.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
