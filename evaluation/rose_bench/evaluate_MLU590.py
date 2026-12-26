"""Run the paired ROSE-Bench evaluation on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["rose"], required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/rose")
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    command = [
        ROOT / "scripts/run_mlu590.sh",
        "--rose",
        "-m",
        "evaluation.rose_bench._run_MLU590",
    ]
    if args.score_only:
        command.append("--score-only")
    subprocess.run(
        command,
        check=True,
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())},
    )


if __name__ == "__main__":
    main()
