"""Evaluate MVSplat on the 25 DTU views used by Tianyi."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("mvsplat",))
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/mvsplat-dtu-mlu590"
    )
    args = parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--mvsplat",
            "-c",
            "from evaluation.mvsplat_dtu.evaluate import main; "
            "from tianyi.platforms.MLU_590.mvsplat.infer import render_mlu; main(render_mlu)",
            "--output-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
