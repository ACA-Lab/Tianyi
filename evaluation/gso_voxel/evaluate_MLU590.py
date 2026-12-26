"""Reconstruct five Google Scanned Objects and score voxel occupancy on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluate import ROOT, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["shape_3d_vqvae"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    directory = (
        args.output_dir or ROOT / "outputs" / args.model / "gso_voxel5-mlu590"
    ).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    prepare(directory)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(directory)}
    launcher = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    subprocess.run(
        [launcher, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--shape-vqvae",
            "-m",
            "evaluation.gso_voxel.score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
