"""Generate and score the three archived DAVIS-2017 pose-control cases."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODULE = "evaluation.steadydancer_davis.evaluate"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("outputs/steadydancer_davis"))
    parser.add_argument("--stage", choices=("prepare", "score"))
    args = parser.parse_args()
    if args.stage == "prepare":
        from evaluation.steadydancer_davis.prepare import prepare

        prepare(args.work)
    elif args.stage == "score":
        from evaluation.steadydancer_davis.score import score

        score(args.work)
    else:
        work = Path("/workspace") / args.work
        env = {**os.environ, "GPU_ID": os.environ.get("GPU_ID", "0,1,2,3")}
        for stage in ("prepare", "generate", "score"):
            if stage == "generate":
                command = [
                    ROOT / "tianyi/models/steadydancer_14b/run.sh",
                    work / "samples.json",
                ]
            else:
                command = [
                    ROOT / "scripts/run_a100.sh",
                    "a100-cu124-steadydancer-cpu",
                    "python",
                    "-m",
                    MODULE,
                    "--work",
                    work,
                    "--stage",
                    stage,
                ]
            subprocess.run(command, env=env, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
