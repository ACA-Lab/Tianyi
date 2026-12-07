"""Evaluate GLUE STS-B sentence similarity with MetaX C500 inference."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.text_benchmark import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("pig_encoder",), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "glue_stsb"
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.glue_stsb.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_MUXI_PYTHONPATH": (
                "/opt/ComfyUI-0.37:/opt/tianyi/calcuis-nodes:"
                "/opt/tianyi/comfyui-0.37:/opt/tianyi/comfyui:/opt/tianyi/benchmark-data"
            ),
        },
        check=True,
    )


if __name__ == "__main__":
    main()
