"""Measure MetaX C500 photo restoration on 100 paired DIV2K validation crops."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, choices=("nomos8k_dat_x4", "realwebphoto_dat2_x4")
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = args.output_dir or ROOT / "outputs" / args.model / "div2k-dat-muxic500"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    launcher = ROOT / "scripts/run_muxic500.sh"
    subprocess.run(
        [
            launcher,
            "-m",
            "evaluation.div2k_dat.generate",
            "--platform",
            "muxic500",
            "--model",
            args.model,
        ],
        env={
            **env,
            "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/spandrel041:/opt/tianyi/hairfastgan/deps",
        },
        check=True,
    )
    subprocess.run(
        [launcher, "--cpu", "-m", "evaluation.div2k_dat.score"],
        env={
            **env,
            "TIANYI_MUXI_PYTHONPATH": (
                "/opt/tianyi/hairfastgan/deps:/opt/tianyi/clean-fid:/opt/tianyi/wam:"
                "/opt/tianyi/vbench-runtime/lib/python3.10/site-packages"
            ),
        },
        check=True,
    )


if __name__ == "__main__":
    main()
