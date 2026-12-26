"""Measure validity and connectivity on 25 StableText2Brick prompts on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["brickgpt"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (
        args.output_dir or Path("outputs/MLU_590") / args.model / "stable_text2brick"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--brickgpt",
            "-m",
            "evaluation.stable_text2brick._run_mlu",
            "--output-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
