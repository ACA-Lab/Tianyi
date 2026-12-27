"""Evaluate Energy Matching against the CIFAR-10 test split on Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.cifar10_distribution.evaluate import ROOT, SAMPLE_COUNT, SHARD_COUNT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/energy_matching_cifar10/cifar10_ascend910b",
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}

    if not args.score_only:
        launcher = ROOT / "tianyi/platforms/Ascend_910B/energy_matching_cifar10/run.sh"
        shard_size = SAMPLE_COUNT // SHARD_COUNT
        for start in range(0, SAMPLE_COUNT, shard_size):
            subprocess.run(
                [
                    launcher,
                    "--start",
                    str(start),
                    "--count",
                    str(shard_size),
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
            "evaluation.cifar10_distribution._score",
            "--device",
            "cpu",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
