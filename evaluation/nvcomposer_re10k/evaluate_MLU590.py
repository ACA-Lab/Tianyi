"""Evaluate NVComposer on the RealEstate10K camera path."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["nvcomposer"])
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "re10k-mlu590"
    command = [
        ROOT / "scripts/run_mlu590.sh",
        "--nvcomposer",
        "-m",
        "evaluation.nvcomposer_re10k.score_MLU590",
    ]
    if args.score_only:
        command.append("--score-only")
    subprocess.run(
        command,
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
