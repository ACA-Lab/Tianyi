"""Evaluate the Forza-ia drawing distribution on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/forza_ia/muxic500"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            *(["--cpu"] if args.score_only else []),
            "-m",
            "evaluation.child_drawing_hog.evaluate",
            "--output",
            "/outputs",
            *(["--predictions", "/outputs/generated"] if args.score_only else []),
        ],
        env={
            **os.environ,
            "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/clean-fid",
            "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        },
        check=True,
    )


if __name__ == "__main__":
    main()
