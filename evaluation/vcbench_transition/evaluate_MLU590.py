"""Evaluate MergeGreen on five VC-Bench video windows."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["ltx23_mergegreen"])
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "vcbench_mlu590"
    command = [
        ROOT / "scripts/run_mlu590.sh",
        "--ltx-video-edit",
        "-m",
        "evaluation.vcbench_transition._mergegreen_MLU590",
        "--output",
        "/outputs",
    ]
    if args.score_only:
        command.append("--score-only")
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    subprocess.run(command, check=True, env=env)


if __name__ == "__main__":
    main()
