"""Evaluate FreeSplatter-S on the ten frozen CO3D image pairs on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.text_benchmark import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["freesplatter_scene"], required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/freesplatter_scene/co3d_muxic500"),
    )
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": (
            "/opt/tianyi/freesplatter:/opt/tianyi/freesplatter/deps:"
            "/opt/tianyi/benchmark-data"
        ),
    }
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.co3d_freesplatter._score_MUXIC500",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
