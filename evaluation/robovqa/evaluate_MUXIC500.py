"""Run all 110 questions in NVIDIA's RoboVQA subset on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.text_benchmark import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("cosmos_reason1_7b",), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "robovqa"
    env = dict(os.environ)
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/cosmos-reason1:"
        "/opt/tianyi/cosmos-reason1/deps:/opt/tianyi/transformers-4.51"
    )
    env["TIANYI_OUTPUT_DIR"] = str(output.resolve())
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.robovqa.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
