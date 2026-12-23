"""Evaluate Wan2.2 Animate on one X-Dance clip."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["wan22_animate"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / "xdance-input"
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--wan22-animate",
            "-m",
            "evaluation.xdance_pose._score_mlu590",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
