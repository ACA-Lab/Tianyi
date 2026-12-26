"""Evaluate MotionCrafter on eight Sintel frames using MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.text_benchmark import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["motioncrafter"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (
        args.output_dir
        or ROOT / "outputs" / args.model / "sintel_motioncrafter_muxic500"
    )
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "PYTORCH_ENABLE_SAME_RAND_A100": "1",
        "TIANYI_MUXI_OMP_NUM_THREADS": "6",
        "TIANYI_MUXI_PYTHONPATH": (
            "/opt/tianyi/motioncrafter:/opt/tianyi/qwen-edit-sdpa:"
            "/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51:"
            "/opt/tianyi/pillow-12.3:/opt/tianyi/vace-preview"
        ),
    }
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.sintel_motioncrafter.score",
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
