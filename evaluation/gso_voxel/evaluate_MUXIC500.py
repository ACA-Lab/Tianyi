"""Reconstruct and score five Google Scanned Objects on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.gso_voxel.evaluate import ROOT, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/gso_voxel/muxic500"
    )
    directory = parser.parse_args().output_dir.resolve()
    prepare(directory)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(directory)}
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500/shape_3d_vqvae/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [ROOT / "scripts/run_muxic500.sh", "--cpu", "-m", "evaluation.gso_voxel.score"],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
