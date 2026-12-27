"""Measure FreeSplatter-S pose AUC@20 on ten CO3D image pairs on Ascend 910B."""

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
    output = args.output_dir or ROOT / "outputs" / args.model / "co3d-ascend910b"
    subprocess.run(
        [
            ROOT / "scripts/run_ascend910b.sh",
            "-m",
            "evaluation.co3d_freesplatter._run_ascend910b",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_ASCEND_PYTHONPATH": "/opt/tianyi/freesplatter",
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
        },
        check=True,
    )


if __name__ == "__main__":
    main()
