"""Run the three Puffin-Und camera examples on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.puffin_und.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/puffin/puffin_und_muxic500"
    )
    output = parser.parse_args().output_dir.resolve()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    evaluator = [
        ROOT / "scripts/run_muxic500.sh",
        "--cpu",
        "-m",
        "evaluation.puffin_und.benchmark",
    ]
    launcher = ROOT / "tianyi/platforms/MUXI_C500/puffin/run.sh"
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
