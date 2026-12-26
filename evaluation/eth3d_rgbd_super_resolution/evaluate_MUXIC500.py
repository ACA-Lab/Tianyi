"""Evaluate ETH3D RGB-D super-resolution on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("ldm3d_sr",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = (
        args.output_dir
        or ROOT / "outputs" / args.model / "eth3d_rgbd_super_resolution_muxic500"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.eth3d_rgbd_super_resolution.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_MUXI_PYTHONPATH": (
                "/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.36:"
                "/opt/tianyi/transformers-4.51:/opt/tianyi/ldm3d-sr"
            ),
        },
        check=True,
    )


if __name__ == "__main__":
    main()
