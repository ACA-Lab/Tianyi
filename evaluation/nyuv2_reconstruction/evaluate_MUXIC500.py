"""Evaluate Emu3.5 image reconstruction on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("emu35_vision_tokenizer",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = (
        args.output_dir
        or ROOT / "outputs" / args.model / "nyuv2_reconstruction_muxic500"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.nyuv2_reconstruction.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/emu35:/opt/tianyi/transformers-4.57:/opt/tianyi/da3",
        },
        check=True,
    )


if __name__ == "__main__":
    main()
