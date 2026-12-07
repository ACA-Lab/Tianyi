"""Evaluate MetaX C500 FastGAN samples against 12 iNaturalist seashell photos."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.seashell_kid.evaluate import ROOT

MODEL = "fastgan_shells"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / MODEL / "seashell_kid_muxic500",
    )
    args = parser.parse_args()

    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500" / MODEL / "run.sh",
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
            "--cpu",
            "-m",
            "evaluation.seashell_kid.score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
