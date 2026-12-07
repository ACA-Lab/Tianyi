"""Evaluate StreamVGGT on the 15 ETH3D views on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("streamvggt",), required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/streamvggt-mlu590"
    )
    args = parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--streamvggt",
            "-c",
            "from evaluation.eth3d_stream_depth.score import main; "
            "from tianyi.platforms.MLU_590.streamvggt.infer import load_model, predict_depth; "
            "main(load_model, predict_depth)",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
