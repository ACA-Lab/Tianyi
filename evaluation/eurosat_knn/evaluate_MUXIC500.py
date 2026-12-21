"""Evaluate DINOv3 land-cover classification on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.text_benchmark import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("dinov3_vitl16",), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "eurosat_knn_muxic500"
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.eurosat_knn.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
            "--devices",
            "1",
            "--dataset-mirror",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_MUXI_PYTHONPATH": (
                "/opt/tianyi/transformers-4.57:/opt/tianyi/benchmark-data"
            ),
        },
        check=True,
    )


if __name__ == "__main__":
    main()
