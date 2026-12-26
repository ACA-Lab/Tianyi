"""Evaluate 100 ConFlux volumes against the LIDC-IDRI subset on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.conflux_lidc.protocol import GENERATION_ARGS

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/conflux/lidc100_muxic500")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    runner = ROOT / "scripts/run_muxic500.sh"
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_OMP_NUM_THREADS": "8",
    }
    if not args.score_only:
        subprocess.run(
            [runner, "--cpu", "-m", "evaluation.conflux_lidc.prepare"],
            env={**env, "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/conflux/prep"},
            check=True,
        )
        subprocess.run(
            [ROOT / "tianyi/platforms/MUXI_C500/conflux/run.sh", *GENERATION_ARGS],
            env=env,
            check=True,
        )
    subprocess.run(
        [runner, "--cpu", "-m", "evaluation.conflux_lidc.score"],
        env={**env, "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/conflux/score"},
        check=True,
    )


if __name__ == "__main__":
    main()
