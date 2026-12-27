"""Run the three Puffin-Und camera examples on Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.puffin_und.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/puffin/puffin_und-ascend910b"
    )
    output = parser.parse_args().output_dir.resolve()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    evaluator = [
        ROOT / "scripts/run_ascend910b.sh",
        "-m",
        "evaluation.puffin_und.benchmark",
    ]
    launcher = ROOT / "tianyi/platforms/Ascend_910B/puffin/run.sh"
    for command in (
        [*evaluator, "prepare"],
        [
            launcher,
            "--requests",
            "/outputs/requests.json",
            "--output",
            "/outputs/predictions.json",
        ],
        [*evaluator, "score"],
    ):
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
