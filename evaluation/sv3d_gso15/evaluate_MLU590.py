"""Evaluate the frozen SV3D_p GSO-15 camera subset on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("sv3d_p",), required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/sv3d_gso15-mlu590"
    )
    args = parser.parse_args()
    runner = ROOT / "scripts/run_mlu590.sh"
    benchmark = "evaluation.sv3d_gso15.evaluate"
    launcher = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    commands = (
        (runner, "--sv3d-score", "-m", benchmark, "prepare", "--work-dir", "/outputs"),
        (launcher, "--requests", "/outputs/requests.json"),
        (runner, "--sv3d-score", "-m", benchmark, "score", "--work-dir", "/outputs"),
    )
    for command in commands:
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
