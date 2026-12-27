"""Reconstruct and score five Google Scanned Objects on Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.gso_voxel.evaluate import ROOT, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/gso_voxel/ascend910b"
    )
    directory = parser.parse_args().output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    prepare(directory)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(directory)}
    subprocess.run(
        [
            ROOT / "tianyi/platforms/Ascend_910B/shape_3d_vqvae/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            "bash",
            ROOT / "scripts/run_ascend910b.sh",
            "-m",
            "evaluation.gso_voxel.score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
