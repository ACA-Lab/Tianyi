"""Evaluate ByT5 Small byte-span reconstruction on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.text_benchmark import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/byt5_small/wikitext_byte",
    )
    args = parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.wikitext_byte.score",
            "--model",
            "byt5_small",
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/transformers-4.51:/opt/tianyi/benchmark-data",
            "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        },
        check=True,
    )


if __name__ == "__main__":
    main()
