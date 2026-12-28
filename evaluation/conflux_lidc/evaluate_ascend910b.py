"""Compare 100 ConFlux chest CT volumes on Ascend 910B with LIDC-IDRI."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.conflux_lidc.evaluate import ROOT
from evaluation.conflux_lidc.protocol import GENERATION_ARGS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/conflux/lidc100_ascend910b")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    runner = ["bash", ROOT / "scripts/run_ascend910b.sh", "-m"]
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    if not args.score_only:
        subprocess.run(
            [*runner, "evaluation.conflux_lidc.prepare"],
            env={**env, "TIANYI_ASCEND_PYTHONPATH": "/opt/tianyi/conflux/prep"},
            check=True,
        )
        subprocess.run(
            [ROOT / "tianyi/platforms/Ascend_910B/conflux/run.sh", *GENERATION_ARGS],
            env=env,
            check=True,
        )
    subprocess.run([*runner, "evaluation.conflux_lidc.score"], env=env, check=True)


if __name__ == "__main__":
    main()
