"""Evaluate DreamCube on three Holo360D panoramas using MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("dreamcube",), required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/dreamcube/holo360d_depth-mlu590",
    )
    args = parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--dreamcube",
            "-c",
            "from tianyi.platforms.MLU_590.dreamcube.infer import load_model, generate; "
            "from evaluation.holo360d_depth.score import main; "
            "main(load_model, generate)",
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
