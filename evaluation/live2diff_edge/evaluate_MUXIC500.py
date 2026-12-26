"""Measure edge retention over the 44 paired Live2Diff frames on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.text_benchmark import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("live2diff",), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs/live2diff/live2diff-edge-muxic500"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/live2diff:/opt/tianyi/live2diff/deps:/opt/tianyi/vace-preview"
    )
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.live2diff_edge.score",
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
