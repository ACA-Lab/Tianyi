"""Evaluate DAT super-resolution on the 100 DIV2K validation crops on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, choices=["nomos8k_dat_x4", "realwebphoto_dat2_x4"]
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "div2k_dat-mlu590"
    launcher = ROOT / "scripts/run_mlu590.sh"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    subprocess.run(
        [
            launcher,
            "--div2k-dat",
            "-c",
            (
                "from evaluation.div2k_dat.generate import main; "
                "main(model_package='tianyi.platforms.MLU_590')"
            ),
            "--model",
            args.model,
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [launcher, "--div2k-dat-score", "-m", "evaluation.div2k_dat.score"],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
