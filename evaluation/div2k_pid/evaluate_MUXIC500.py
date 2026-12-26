"""Run PiD FLUX 2K on the official DIV2K validation pairs on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/pid_flux_2k"))
    args = parser.parse_args()
    runtime = "/opt/tianyi/pid/deps:/opt/tianyi/pid:/opt/tianyi/transformers-4.57:/opt/tianyi/diffusers-0.35"
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.div2k_pid.score",
            "--model",
            "pid_flux_2k",
            "--output-dir",
            "/outputs",
        ],
        check=True,
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
            "TIANYI_MUXI_PYTHONPATH": f"{runtime}:/opt/tianyi/clean-fid",
        },
    )


if __name__ == "__main__":
    main()
