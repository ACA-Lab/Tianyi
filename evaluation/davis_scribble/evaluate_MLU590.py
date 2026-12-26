"""Evaluate AnimateDiff SparseCtrl Scribble on DAVIS validation clips."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def evaluate():
    from tianyi.platforms.MLU_590.animatediff_sparsectrl_scribble.infer import (
        prepare_device,
    )

    device = prepare_device()
    from evaluation.davis_scribble.score import main

    main(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, choices=("animatediff_sparsectrl_scribble",)
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (
        args.output_dir or ROOT / "outputs" / args.model / "davis-scribble-mlu590"
    ).resolve()
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--sparsectrl-scribble",
            "-c",
            "from evaluation.davis_scribble.evaluate_MLU590 import evaluate; evaluate()",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output)},
        check=True,
    )


if __name__ == "__main__":
    main()
