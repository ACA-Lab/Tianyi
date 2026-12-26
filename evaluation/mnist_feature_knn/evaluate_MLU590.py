"""Evaluate DINOv3 digit retrieval on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("dinov3_vits16plus",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or Path("outputs") / args.model / "mnist_knn_mlu590"
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--dino-features",
            "-m",
            "evaluation.mnist_feature_knn.score",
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
