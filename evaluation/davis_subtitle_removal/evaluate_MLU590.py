"""Evaluate CLEAR subtitle removal on MLU590 with 15 DAVIS clips."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["clear_cogvideox"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or (
        ROOT / "outputs_mlu590" / args.model / "davis_subtitle_removal"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--clear-cogvideox",
            "-m",
            "evaluation.davis_subtitle_removal.score",
            "--platform",
            "mlu590",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
