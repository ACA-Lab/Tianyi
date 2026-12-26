"""Run Wan-Move on MLU590 and score paired MoveBench frames."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "scripts/run_mlu590.sh"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["wan_move_14b"], required=True)
    parser.add_argument(
        "--work-dir", type=Path, default=ROOT / "outputs/movebench15_mlu590"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.work_dir.resolve())}
    if not args.score_only:
        subprocess.run(
            [RUN, "--wan-move", "-m", "evaluation.movebench_psnr._generate_MLU590"],
            env=env,
            check=True,
        )
    subprocess.run(
        [
            RUN,
            "--wan-move-score",
            "-m",
            "evaluation.movebench_psnr.evaluate",
            "--work-dir",
            "/outputs",
            "--score-only",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
