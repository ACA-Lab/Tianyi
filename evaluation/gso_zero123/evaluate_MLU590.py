"""Evaluate Zero-1-to-3 on MLU590 with the registered GSO views."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("zero123",))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--calibrated", action="store_true")
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / "gso_zero123-mlu590"
    command = [
        ROOT / "scripts/run_mlu590.sh",
        "--zero123",
        "-c",
        "from evaluation.gso_zero123.evaluate import main; "
        "main('tianyi.platforms.MLU_590', ('zero123',))",
        "--model",
        args.model,
        "--output-dir",
        "/outputs",
    ]
    if args.calibrated:
        command.append("--calibrated")
    subprocess.run(
        command,
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
