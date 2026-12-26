"""Evaluate MotionCrafter on the Sintel alley_1 clip."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def evaluate():
    from tianyi.platforms.MLU_590.motioncrafter.infer import prepare_device

    device = prepare_device()
    from evaluation.sintel_motioncrafter.score import main

    main(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("motioncrafter",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (
        args.output_dir or ROOT / "outputs" / args.model / "sintel-mlu590"
    ).resolve()
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--motioncrafter",
            "-c",
            "from evaluation.sintel_motioncrafter.evaluate_MLU590 import evaluate; evaluate()",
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
