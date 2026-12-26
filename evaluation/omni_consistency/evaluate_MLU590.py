"""Evaluate Klein illustration style transfer on OmniConsistency with MLU590."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, choices=["klein_illustration_style_transfer"]
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (
        args.output_dir or ROOT / "outputs" / args.model / "omni-consistency-mlu590"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--klein-illustration-style",
            "-m",
            "evaluation.omni_consistency.evaluate_MLU590",
            "--in-container",
            "--output-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
        check=True,
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--in-container"]:
        sys.argv.pop(1)
        from functools import partial

        from evaluation.omni_consistency.evaluate import main as evaluate
        from evaluation.omni_consistency.evaluate import render
        from tianyi.platforms.MLU_590.klein_illustration_style_transfer.infer import (
            load_model,
            prepare_runtime,
        )

        prepare_runtime()
        evaluate(partial(render, load=load_model), device="mlu:0")
    else:
        main()
