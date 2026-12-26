"""Evaluate the SHARP CoreML companion on DTU scan 103 with MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["sharp_coreml_cuda"])
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/sharp-coreml-mlu590")
    )
    args = parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--apple-sharp",
            "-m",
            "evaluation.sharp_dtu._evaluate_MLU590",
        ],
        check=True,
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())},
    )


if __name__ == "__main__":
    main()
