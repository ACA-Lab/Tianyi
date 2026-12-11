"""Evaluate SCAIL-Preview Q4_K_M on the frozen X-Dance pairs with MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.xdance_video_control.evaluate import ROOT

MODEL = "scail_preview_q4_k_m"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs" / MODEL / "xdance-muxic500"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/vbench-runtime/lib/python3.10/site-packages",
    }
    runner = [ROOT / "scripts/run_muxic500.sh", "--cpu", "-m"]
    if not args.score_only:
        subprocess.run(
            [*runner, "evaluation.scail_preview_xdance.evaluate", "--prepare-only"],
            env=env,
            check=True,
        )
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500" / MODEL / "run.sh",
                "--requests",
                "/outputs/requests.jsonl",
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [*runner, "evaluation.xdance_video_control._score_MUXIC500"],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
