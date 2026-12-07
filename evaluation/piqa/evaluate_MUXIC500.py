"""Evaluate 100 PIQA validation questions on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.text_benchmark import ROOT

RUNTIME_PATHS = {
    "llama_mesh": "/opt/tianyi/transformers-4.51:/opt/tianyi/benchmark-data",
    "shapellm_7b_omni": "/opt/tianyi/benchmark-data",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=RUNTIME_PATHS, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "piqa"
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.piqa.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_MUXI_PYTHONPATH": RUNTIME_PATHS[args.model],
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
        },
        check=True,
    )


if __name__ == "__main__":
    main()
