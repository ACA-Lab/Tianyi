"""Evaluate DINOv3 nearest-neighbor classification on EuroSAT RGB with MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("dinov3_vitl16",), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "eurosat-mlu590"
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--dino-features",
            "-c",
            "from tianyi.platforms.MLU_590.precision import set_precision; "
            "from evaluation.eurosat_knn.score import main; "
            "set_precision(); main(device='mlu:0')",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
