"""Generate and score the 15 MoveBench clips with Wan-Move on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work-dir", type=Path, default=ROOT / "outputs/movebench15_muxic500"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.work_dir.resolve()),
        "TIANYI_MUXI_OMP_NUM_THREADS": "8",
        "TIANYI_MUXI_PYTHONPATH": (
            "/opt/tianyi/wan-move:/opt/tianyi/vace-preview:/opt/tianyi/diffusers-0.35:"
            "/opt/tianyi/stream-diffvsr/deps:/opt/tianyi/transformers-4.57:/opt/tianyi/peft-0.19"
        ),
    }
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            *(("--cpu",) if args.score_only else ()),
            "-m",
            "evaluation.movebench_psnr.evaluate",
            "--work-dir",
            "/outputs",
            *(("--score-only",) if args.score_only else ()),
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
