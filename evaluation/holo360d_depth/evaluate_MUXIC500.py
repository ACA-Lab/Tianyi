"""Evaluate DreamCube radial depth on the fixed Holo360D frames on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("dreamcube",), required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/dreamcube/holo360d_depth-muxic500"),
    )
    args = parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--bash",
            "-c",
            "OPENCV_IO_ENABLE_OPENEXR=1 exec /usr/bin/python3 -B "
            '-m evaluation.holo360d_depth.score "$@"',
            "holo360d",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        check=True,
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
            "TIANYI_MUXI_PYTHONPATH": (
                "/opt/tianyi/dreamcube:/opt/tianyi/dreamcube/deps:"
                "/opt/tianyi/diffusers-0.37"
            ),
            "PYTORCH_ENABLE_SAME_RAND_A100": "1",
        },
    )


if __name__ == "__main__":
    main()
