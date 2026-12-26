"""Evaluate MetaX C500 metric depth on the NYUv2 test subset."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("da3_nested_giant_large",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = args.output_dir or ROOT / "outputs" / args.model / "nyuv2-muxic500"
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.nyuv2_metric_depth.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/da3:/opt/tianyi/da3/src",
        },
        check=True,
    )


if __name__ == "__main__":
    main()
