"""Evaluate Keras DDIM on C500 with the frozen iNaturalist flower photos."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.inat_flowers.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["keras_ddim_flowers"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "inat_flowers_muxic500"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    launcher = ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh"
    runner = ROOT / "scripts/run_muxic500.sh"
    subprocess.run(
        [launcher, "--count", "100", "--output-dir", "/outputs/generated"],
        env=env,
        check=True,
    )
    env["TIANYI_MUXI_PYTHONPATH"] = "/opt/tianyi/inat-flowers/prepare"
    subprocess.run(
        [runner, "--cpu", "-S", "-m", "evaluation.inat_flowers.prepare"],
        env=env,
        check=True,
    )
    env["TIANYI_MUXI_PYTHONPATH"] = "/opt/tianyi/inat-flowers/score"
    env["TIANYI_MUXI_OMP_NUM_THREADS"] = "8"
    subprocess.run(
        [
            runner,
            "--cpu",
            "--bash",
            "-c",
            "OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=8 exec /usr/bin/python3 -BS -m evaluation.inat_flowers._score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
