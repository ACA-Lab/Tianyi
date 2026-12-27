"""Evaluate multi-view depth on the 15 ETH3D views with Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["dvlt"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "eth3d-ascend910b"
    subprocess.run(
        [
            ROOT / "scripts/run_ascend910b.sh",
            "-m",
            "evaluation.eth3d_scene_depth.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_ASCEND_PYTHONPATH": "/opt/eth3d:/opt/tianyi/dvlt/src",
        },
        check=True,
    )


if __name__ == "__main__":
    main()
