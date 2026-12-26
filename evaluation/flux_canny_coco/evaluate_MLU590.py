"""Evaluate edge agreement on 100 COCO images with FLUX.1 Canny on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("flux_1_canny_dev",), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "flux-canny-coco-mlu590"
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--flux-control-dev",
            "-m",
            "evaluation.flux_canny_coco.score",
            "--model",
            args.model,
            "--model-package",
            "tianyi.platforms.MLU_590",
            "--output-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
