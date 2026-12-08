"""Evaluate C500 OmniArt images against the NGA open-access reference set."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.clean_fid.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/stylegan2_omniart/nga_omniart_muxic500",
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    if not args.score_only:
        launcher = ROOT / "tianyi/platforms/MUXI_C500/stylegan2_omniart/run.sh"
        subprocess.run(
            [
                launcher,
                "--seed",
                "42",
                "--count",
                "100",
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
            "evaluation.nga_omniart._score",
            "--device",
            "cpu",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
