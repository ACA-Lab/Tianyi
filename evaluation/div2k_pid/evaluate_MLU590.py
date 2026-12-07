"""Evaluate the four-step PiD decoder on DIV2K on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("pid_flux_2k",), required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/div2k-pid-mlu590"
    )
    args = parser.parse_args()

    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--pid",
            "-m",
            "evaluation.div2k_pid.score",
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
