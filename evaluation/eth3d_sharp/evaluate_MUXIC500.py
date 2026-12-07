"""Evaluate Apple SHARP on the ETH3D relief scene on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYTHONPATH = (
    "/opt/tianyi/apple-sharp/src:/opt/tianyi/apple-sharp:/opt/tianyi/apple-sharp/deps"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("apple_sharp",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "eth3d_sharp"
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.eth3d_sharp.evaluate",
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "DISABLE_PYTORCH_USE_FLASHATTN": "1",
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_MUXI_PYTHONPATH": PYTHONPATH,
        },
        check=True,
    )


if __name__ == "__main__":
    main()
