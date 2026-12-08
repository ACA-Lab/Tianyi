"""Evaluate LLaMA-Mesh Q4_K_M on the frozen PIQA questions on MetaX C500."""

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
        default=ROOT / "outputs/llama_mesh_q4_k_m/piqa-muxic500",
    )
    args = parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.piqa_token.score",
            "--model",
            "llama_mesh_q4_k_m",
            "--platform",
            "MUXI_C500",
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/benchmark-data",
            "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        },
        check=True,
    )


if __name__ == "__main__":
    main()
