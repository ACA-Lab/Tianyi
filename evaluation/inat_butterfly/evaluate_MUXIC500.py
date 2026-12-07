"""Evaluate 100 C500 DDPM samples against the frozen iNaturalist photo set."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.clean_fid.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/volodymyr_butterfly_ddpm"
    )
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500/volodymyr_butterfly_ddpm/run.sh",
            "--count",
            "100",
            "--seed",
            "42",
            "--output-dir",
            "/outputs/generated",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--cpu",
            "-m",
            "evaluation.inat_butterfly._score",
            "tianyi/models/volodymyr_butterfly_ddpm/config.json",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
