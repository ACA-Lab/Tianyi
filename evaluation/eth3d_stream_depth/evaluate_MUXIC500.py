"""Run the ETH3D streaming depth benchmark on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("streamvggt",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = (
        args.output_dir or ROOT / "outputs" / args.model / "eth3d_stream_depth_muxic500"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.eth3d_stream_depth.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/streamvggt/src:/opt/tianyi/transformers-4.57",
        },
        check=True,
    )


if __name__ == "__main__":
    main()
