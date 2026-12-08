"""Render and score the held-out EasyVolcap DTU view on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/easyvolcap_dtu")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/dora-render:/opt/tianyi/gigatime/deps",
    }
    cpu = [ROOT / "scripts/run_muxic500.sh", "--cpu", "-m"]
    if not args.score_only:
        subprocess.run([*cpu, "evaluation.easyvolcap_dtu.fixture"], env=env, check=True)
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/easyvolcap/run.sh",
                "--scene",
                "/outputs/scan103_target_23",
                "--output-dir",
                "/outputs/generated",
            ],
            env=env,
            check=True,
        )
    subprocess.run([*cpu, "evaluation.easyvolcap_dtu.score"], env=env, check=True)


if __name__ == "__main__":
    main()
