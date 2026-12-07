"""Evaluate WikiText-103 span denoising likelihood on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.text_benchmark import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("t5_v11_xl",), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "wikitext_span_nll"
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.wikitext_span_nll.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/transformers-4.57:/opt/tianyi/benchmark-data",
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
        },
        check=True,
    )


if __name__ == "__main__":
    main()
