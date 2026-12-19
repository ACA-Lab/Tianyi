"""Evaluate ReStyle on the 100 YouTube-VOS and WikiArt pairs."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["ltx23_restyle"])
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    output = ROOT / "outputs" / args.model
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launch = ROOT / "scripts/run_mlu590.sh"
    runner = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    if not args.score_only:
        subprocess.run(
            [launch, "--restyle-prep", "-m", "evaluation.ltx23_restyle.prepare"],
            env=env,
            check=True,
        )
        subprocess.run(
            [runner, "--requests", "/outputs/requests.jsonl"], env=env, check=True
        )
    subprocess.run(
        [launch, "--vbench-cpu", "-m", "evaluation.ltx23_restyle.score"],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
