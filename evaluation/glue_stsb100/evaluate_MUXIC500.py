"""Evaluate XLabs FLUX T5 sentence similarity on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.text_benchmark import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=("xlabs_xflux_text_encoders",), required=True
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "glue_stsb100"
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.glue_stsb100.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
            "--device",
            "cuda:0",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/transformers-4.57",
        },
        check=True,
    )


if __name__ == "__main__":
    main()
