"""Render and score the held-out EasyVolcap DTU view on Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/easyvolcap_dtu_ascend910b")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_ASCEND_PYTHONPATH": "/workspace:/opt/tianyi/easyvolcap:/opt/tianyi/easyvolcap/deps",
    }
    launcher = ["bash", ROOT / "scripts/run_ascend910b.sh", "-m"]
    if not args.score_only:
        subprocess.run(
            [*launcher, "evaluation.easyvolcap_dtu.fixture"], env=env, check=True
        )
        subprocess.run(
            [
                ROOT / "tianyi/platforms/Ascend_910B/easyvolcap/run.sh",
                "--scene",
                "/outputs/scan103_target_23",
                "--output-dir",
                "/outputs/generated",
            ],
            env=env,
            check=True,
        )
    subprocess.run([*launcher, "evaluation.easyvolcap_dtu.score"], env=env, check=True)


if __name__ == "__main__":
    main()
