"""Evaluate MVSplat on the DTU fixture with MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("mvsplat",))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/mvsplat_dtu")
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/workspace:/opt/tianyi/mvsplat:/opt/tianyi/mvsplat/deps:/opt/tianyi/stream-diffvsr/deps:/opt/tianyi/clean-fid",
    }
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.mvsplat_dtu.evaluate_MUXIC500",
            "--output-dir",
            "/outputs",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    if Path("/opt/tianyi/mvsplat/config").is_dir():
        from evaluation.mvsplat_dtu.evaluate import main as evaluate
        from tianyi.platforms.MUXI_C500.mvsplat.infer import render

        evaluate(render)
    else:
        main()
