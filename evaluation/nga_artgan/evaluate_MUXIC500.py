"""Evaluate ArtGAN on the frozen NGA painting set with MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/artgan/nga_muxic500")
    )
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": (
            "/opt/tianyi/michelangelo/deps:/opt/tianyi/wam:/opt/tianyi/clean-fid"
        ),
    }
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500/artgan/run.sh",
            "--seed",
            "42",
            "--count",
            "10000",
            "--output-dir",
            "/outputs/generated",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [ROOT / "scripts/run_muxic500.sh", "-m", "evaluation.nga_artgan._score"],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
