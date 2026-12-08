"""Evaluate MAXIM deblurring on the paired GoPro test crops on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("maxim_s3_gopro",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = args.output_dir or ROOT / "outputs" / args.model / "gopro-muxic500"
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.gopro_deblur.score",
            "--platform",
            "muxic500",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        check=True,
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/whitebox",
        },
    )


if __name__ == "__main__":
    main()
