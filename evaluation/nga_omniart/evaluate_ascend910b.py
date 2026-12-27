"""Evaluate Ascend 910B OmniArt images against the NGA open-access reference set."""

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
        default=ROOT / "outputs/stylegan2_omniart/nga_omniart_ascend910b",
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    if not args.score_only:
        launcher = ROOT / "tianyi/platforms/Ascend_910B/stylegan2_omniart/run.sh"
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
            "bash",
            ROOT / "scripts/run_ascend910b.sh",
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
