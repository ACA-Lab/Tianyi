"""Evaluate Zero123 checkpoints on MLU590 with the registered GSO views."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    models = ("zero123", "stable_zero123")
    parser.add_argument("--model", required=True, choices=models)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--calibrated", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / f"gso_{args.model}-mlu590"
    command = [
        ROOT / "scripts/run_mlu590.sh",
        "--zero123",
        "-m",
        "evaluation.gso_zero123.evaluate",
        "--platform",
        "mlu590",
        "--model",
        args.model,
        "--output-dir",
        "/outputs",
    ]
    subprocess.run(
        command,
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
