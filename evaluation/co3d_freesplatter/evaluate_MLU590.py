"""Measure FreeSplatter-S pose AUC@20 on ten CO3D image pairs on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["freesplatter_scene"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (
        args.output_dir or Path("outputs/MLU_590") / args.model / "co3d_freesplatter"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--freesplatter",
            "-m",
            "evaluation.co3d_freesplatter._run_mlu",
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
