"""Evaluate Energy Matching against the CIFAR-10 test split on MetaX C500."""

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
        default=ROOT / "outputs/energy_matching_cifar10/cifar10_muxic500",
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}

    if not args.score_only:
        launcher = ROOT / "tianyi/platforms/MUXI_C500/energy_matching_cifar10/run.sh"
        shard_size = SAMPLE_COUNT // SHARD_COUNT
        # The accepted C500 run generated position 0 on its own.
        boundaries = [0, 1, *range(shard_size, SAMPLE_COUNT + 1, shard_size)]
        for start, end in zip(boundaries, boundaries[1:]):
            subprocess.run(
                [
                    launcher,
                    "--start",
                    str(start),
                    "--count",
                    str(end - start),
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
            "evaluation.cifar10_distribution._score",
            "--device",
            "cpu",
        ],
        env={**env, "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/clean-fid"},
        check=True,
    )


if __name__ == "__main__":
    main()
