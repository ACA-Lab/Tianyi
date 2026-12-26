"""Measure CogVideoX Canny edge fidelity on REDS on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/reds_cogvideox_canny")
    )
    args = parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.reds_cogvideox_canny.evaluate",
            "--output-dir",
            "/outputs",
        ],
        check=True,
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
            "TIANYI_MUXI_PYTHONPATH": (
                "/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/cogvideox-canny:"
                "/opt/tianyi/transformers-4.51:/opt/tianyi/diffusers-0.36:"
                "/opt/tianyi/vace-preview:/opt/tianyi/clean-fid:/opt/tianyi/gigatime/deps"
            ),
        },
    )


if __name__ == "__main__":
    main()
