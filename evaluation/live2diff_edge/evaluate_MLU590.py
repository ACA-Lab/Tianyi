"""Measure edge retention over 44 paired Live2Diff frames on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def evaluate():
    from tianyi.platforms.MLU_590.live2diff.infer import configure

    configure()
    from evaluation.live2diff_edge.score import main

    main()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["live2diff"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs/live2diff/edge-mlu590"
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--live2diff",
            "-c",
            "from evaluation.live2diff_edge.evaluate_MLU590 import evaluate; evaluate()",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
        check=True,
    )
