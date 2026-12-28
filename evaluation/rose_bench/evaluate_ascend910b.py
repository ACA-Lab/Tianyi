"""Run ROSE-Bench on Ascend 910B and compute PSNR, SSIM and LPIPS on CPU."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/rose/rose-bench-ascend910b"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    command = [
        ROOT / "scripts/run_ascend910b.sh",
        "-m",
        "evaluation.rose_bench._run_ascend910b",
    ]
    if args.score_only:
        command.append("--score-only")
    subprocess.run(
        command,
        check=True,
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
            "TIANYI_ASCEND_PYTHONPATH": "/opt/tianyi/rose:/opt/sd1:/opt/wan",
        },
    )


if __name__ == "__main__":
    main()
