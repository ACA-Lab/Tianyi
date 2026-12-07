"""Generate and score MetaX C500 samples against the processed CelebA test split."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.celeba_kid.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/celeba64_muxic500"
    )
    args = parser.parse_args()

    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500/scoresdeve_ema_celeba64/run.sh",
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
    env["TIANYI_MUXI_PYTHONPATH"] = "/opt/tianyi/clean-fid:/opt/tianyi/wam"
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.celeba_kid._score",
            "tianyi/models/scoresdeve_ema_celeba64/config.json",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
