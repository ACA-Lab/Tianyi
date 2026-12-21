"""Evaluate MV-DUSt3R reference depth on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("mv_dust3r",))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/mv_dust3r/seven_scenes_reference_muxic500",
    )
    args = parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.seven_scenes_reference.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
            "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/mv-dust3r",
        },
        check=True,
    )


if __name__ == "__main__":
    main()
