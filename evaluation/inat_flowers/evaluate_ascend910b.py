"""Evaluate 100 Ascend 910B flower samples against iNaturalist references."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.inat_flowers.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/keras_ddim_flowers/inat_flowers-ascend910b",
    )
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    runner = ROOT / "tianyi/platforms/Ascend_910B/keras_ddim_flowers/run.sh"
    subprocess.run(
        [runner, "--count", "100", "--output-dir", "/outputs/generated"],
        env=env,
        check=True,
    )
    launcher = ["bash", ROOT / "scripts/run_ascend910b.sh", "-m"]
    subprocess.run(
        [*launcher, "evaluation.inat_flowers.prepare"],
        env={**env, "TIANYI_ASCEND_PYTHONPATH": "/opt/maxim"},
        check=True,
    )
    subprocess.run([*launcher, "evaluation.inat_flowers._score"], env=env, check=True)


if __name__ == "__main__":
    main()
