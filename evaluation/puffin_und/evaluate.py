"""Run Puffin camera understanding and score the frozen Puffin-Und subset."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/puffin/puffin_und"
    )
    output = parser.parse_args().output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    evaluator = [
        ROOT / "scripts/run_a100.sh",
        "a100-cu124-py310-cpu",
        "python",
        "-m",
        "evaluation.puffin_und.benchmark",
    ]
    commands = [
        [*evaluator, "prepare"],
        [
            ROOT / "tianyi/models/puffin/run.sh",
            "--requests",
            "/outputs/requests.json",
            "--output",
            "/outputs/predictions.json",
        ],
        [*evaluator, "score"],
    ]
    for command in commands:
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
