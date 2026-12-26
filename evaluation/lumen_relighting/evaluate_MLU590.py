"""Evaluate the Lumen author example on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["lumen"])
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/lumen-mlu590"))
    args = parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--lumen",
            "-m",
            "evaluation.lumen_relighting._evaluate_MLU590",
        ],
        check=True,
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())},
    )


if __name__ == "__main__":
    main()
