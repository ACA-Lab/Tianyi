"""Generate and score the 15 Terra video continuations on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work-dir", type=Path, default=Path("outputs/terra_continuation")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.work_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/imageio-ffmpeg-0.4.9:/opt/tianyi/ltx23",
    }
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            *(["--cpu"] if args.score_only else []),
            "-m",
            "evaluation.terra_continuation._evaluate_MUXIC500",
            "--work-dir",
            "/outputs",
            *(["--score-only"] if args.score_only else []),
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
