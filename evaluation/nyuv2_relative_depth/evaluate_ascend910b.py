"""Evaluate Depth Anything 3 Base on 100 NYUv2 frames."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["da3_base"], required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "nyuv2-ascend910b"
    subprocess.run(
        [
            "bash",
            ROOT / "scripts/run_ascend910b.sh",
            "-c",
            "from tianyi.platforms.Ascend_910B.da3_base.infer import load_model; "
            "from evaluation.nyuv2_relative_depth.score import main; main(load_model)",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_ASCEND_PYTHONPATH": "/opt/tianyi/da3:/opt/tianyi/da3/src",
        },
        check=True,
    )


if __name__ == "__main__":
    main()
