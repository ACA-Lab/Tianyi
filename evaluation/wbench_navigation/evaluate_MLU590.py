"""Measure first-turn WBench navigation Accuracy on one MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["hunyuan_gamecraft"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "wbench-mlu590"
    for runtime, stage in (
        ("--gamecraft", "generate_MLU590"),
        ("--wbench", "score_MLU590"),
    ):
        subprocess.run(
            [
                ROOT / "scripts/run_mlu590.sh",
                runtime,
                "-m",
                f"evaluation.wbench_navigation.{stage}",
                "--output",
                "/outputs",
            ],
            env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
            check=True,
        )


if __name__ == "__main__":
    main()
