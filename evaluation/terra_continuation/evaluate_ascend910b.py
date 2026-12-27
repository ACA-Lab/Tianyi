"""Generate and score the 15 Terra video continuations on Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work-dir", type=Path, default=Path("outputs/terra_continuation_ascend910b")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.work_dir.resolve()),
        "TIANYI_ASCEND_PYTHONPATH": "/opt/wan",
    }
    subprocess.run(
        [
            "bash",
            ROOT / "scripts/run_ascend910b.sh",
            "-c",
            (
                "from evaluation.terra_continuation.evaluate import main; "
                "from tianyi.platforms.Ascend_910B.terra.infer import run; run(main)"
            ),
            "--work-dir",
            "/outputs",
            *(["--score-only"] if args.score_only else []),
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
