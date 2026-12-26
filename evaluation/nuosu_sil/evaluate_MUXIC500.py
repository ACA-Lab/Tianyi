"""Evaluate C500 Yi glyphs against the published Nuosu SIL typeface."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.clean_fid.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/yi_syllable_diffusion"
    )
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500/yi_syllable_diffusion/run.sh",
            "--count",
            "100",
            "--seed",
            "42",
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
            "evaluation.nuosu_sil._score",
            "tianyi/models/yi_syllable_diffusion/config.json",
        ],
        env={
            **env,
            "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/clean-fid:/opt/tianyi/wam",
        },
        check=True,
    )


if __name__ == "__main__":
    main()
