"""Evaluate camera estimation on the three-image Puffin-Und subset."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("puffin",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    default = ROOT / "outputs" / args.model / "puffin-und-mlu590"
    output = (args.output_dir or default).resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    benchmark = [
        ROOT / "scripts/run_mlu590.sh",
        "-m",
        "evaluation.puffin_und.benchmark",
    ]
    for command in (
        [*benchmark, "prepare"],
        [
            ROOT / "tianyi/platforms/MLU_590/puffin/run.sh",
            "--requests",
            "/outputs/requests.json",
            "--output",
            "/outputs/predictions.json",
        ],
        [*benchmark, "score"],
    ):
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
