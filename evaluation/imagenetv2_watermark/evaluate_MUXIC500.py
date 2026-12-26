"""Evaluate watermark recovery on the frozen ImageNetV2 images on C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("watermark_anything",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or (
        ROOT / "outputs" / args.model / "imagenetv2_watermark_muxic500"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.imagenetv2_watermark.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
            "--devices",
            "1",
        ],
        env={
            **os.environ,
            "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/wam:/opt/tianyi/vbench-runtime/lib/python3.10/site-packages",
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
        },
        check=True,
    )


if __name__ == "__main__":
    main()
