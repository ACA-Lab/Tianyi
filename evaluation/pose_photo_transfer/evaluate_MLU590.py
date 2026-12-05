"""Evaluate pose transfer on the 50 frozen portrait and pose pairs on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONTAINER = ROOT / "scripts/run_mlu590.sh"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("anypose",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = (args.output_dir or Path("outputs") / args.model) / "pose50-mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    settings = Path("tianyi/models") / args.model / "pose.json"
    launcher = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    subprocess.run(
        [CONTAINER, "-m", "evaluation.pose_photo_transfer._benchmark", "50", settings],
        env=env,
        check=True,
    )
    subprocess.run(
        [launcher, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run(
        [CONTAINER, "--imgedit-slow", "-m", "evaluation.imgedit._judge_MLU590"],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
