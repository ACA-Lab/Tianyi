"""Evaluate pixelSplat on the author's RealEstate10K subset on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("pixelsplat",))
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/pixelsplat-re10k-mlu590"
    )
    args = parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--pixelsplat",
            "-c",
            "from evaluation.re10k_subset.score import main; "
            "from tianyi.platforms.MLU_590.pixelsplat.infer import render_mlu; main(render_mlu)",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
