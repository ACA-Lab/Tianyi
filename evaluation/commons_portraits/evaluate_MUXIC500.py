"""Score MetaX C500 reconstructions of the 96 Wikimedia Commons portraits."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        choices=(
            "clearreality_v1",
            "qai_realesrgan_general_x4v3",
            "ultrasharp",
            "ultrasharp_v2",
        ),
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = (
        args.output_dir or ROOT / "outputs" / args.model / "commons-portraits-muxic500"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.commons_portraits.score",
            "--platform",
            "muxic500",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/spandrel042:/opt/tianyi/hairfastgan/deps",
        },
        check=True,
    )


if __name__ == "__main__":
    main()
