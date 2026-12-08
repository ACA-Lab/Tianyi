"""Evaluate LTX video restoration on DAVIS clips on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def evaluate():
    from evaluation.davis_video_restoration.score import main
    from tianyi.platforms.MLU_590.ltx_restoration import prepare_server

    main(prepare_server)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        choices=("ltx23_dearchive", "ltx23_ungrade", "ltx23_uncompress"),
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "davis-mlu590"
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--ltx-restoration",
            "-c",
            "from evaluation.davis_video_restoration.evaluate_MLU590 import evaluate; evaluate()",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
