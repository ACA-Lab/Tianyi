"""Measure SteadyDancer pose control on the three DAVIS-2017 clips."""

import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "scripts/run_mlu590.sh"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["steadydancer_14b"])
    args = parser.parse_args()
    work = Path("/outputs") / args.model / "davis-mlu590"
    evaluator = [
        RUNTIME,
        "--steadydancer-pose",
        "-m",
        "evaluation.steadydancer_davis.evaluate",
        "--work",
        work,
        "--stage",
    ]
    subprocess.run([*evaluator, "prepare"], cwd=ROOT, check=True)
    runner = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    subprocess.run([runner, work / "samples.json"], cwd=ROOT, check=True)
    subprocess.run([*evaluator, "score"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
