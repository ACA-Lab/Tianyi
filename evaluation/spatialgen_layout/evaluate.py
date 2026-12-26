"""Run the single-image SpatialGen layout PSNR evaluation."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "tianyi/models/flux_1_layout_controlnet"
OUTPUT = Path("/outputs")
A100_RUNNER = (ROOT / "scripts/run_a100.sh", "a100-cu117-eval-cpu", "python3")


def evaluate(output_dir, model=MODEL, runner=A100_RUNNER):
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output_dir)}
    scorer = [
        *runner,
        "-m",
        "evaluation.spatialgen_layout.score",
    ]
    subprocess.run([*scorer, "prepare", OUTPUT], env=env, check=True)
    subprocess.run(
        [
            model / "run.sh",
            "--layout",
            OUTPUT / "layout.jpg",
            "--prompt",
            "A modern furnished living room.",
            "--seed",
            "42",
            "--output",
            OUTPUT / "generated.png",
        ],
        env=env,
        check=True,
    )
    subprocess.run([*scorer, "score", OUTPUT], env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/flux_1_layout_controlnet"
    )
    evaluate(parser.parse_args().output_dir)


if __name__ == "__main__":
    main()
