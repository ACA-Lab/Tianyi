"""Evaluate DSINE surface normals on MLU590 with the NYUv2 fixtures."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("dsine",), required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/dsine-mlu590"
    )
    args = parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--dsine",
            "-c",
            "from evaluation.dsine_normals.score import main; "
            "from tianyi.platforms.MLU_590.dsine.infer import load_model; main(load_model)",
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
