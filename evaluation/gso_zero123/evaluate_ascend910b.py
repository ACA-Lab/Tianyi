"""Measure nominal-view PSNR and global SSIM on the GSO objects."""

import argparse
from pathlib import Path

from evaluation.ascend910b import ROOT, run_directory

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=("zero123", "stable_zero123"), default="zero123"
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / f"gso_{args.model}-ascend910b"
    run_directory(
        output,
        "/opt/tianyi/stable-zero123:/opt/tianyi/zero123",
        "-c",
        "from evaluation.gso_zero123.evaluate import main; "
        "main('tianyi.platforms.Ascend_910B')",
        "--model",
        args.model,
    )
