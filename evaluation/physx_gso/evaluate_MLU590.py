"""Reconstruct and score the GSO FIRE_ENGINE mesh with MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

RUNTIMES = {"physx_anything": "--physx-anything", "physx_omni": "--physx-omni"}
ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        choices=RUNTIMES,
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    default = ROOT / "outputs" / args.model / "physx-gso-mlu590"
    output = (args.output_dir or default).resolve()
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            RUNTIMES[args.model],
            "-c",
            'from evaluation.physx_gso.evaluate import main; main("tianyi.platforms.MLU_590")',
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output)},
        check=True,
    )


if __name__ == "__main__":
    main()
