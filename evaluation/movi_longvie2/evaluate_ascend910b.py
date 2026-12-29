"""Generate and score the 15 MOVi-A scenes with LongVie2 on Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.movi_longvie2.evaluate import ROOT

RUN = ROOT / "tianyi/platforms/Ascend_910B/longvie2/run.sh"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/longvie2_ascend910b/movi_a"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    if not args.score_only:
        subprocess.run([RUN, "--prepare"], check=True, env=env)
        subprocess.run(
            [RUN, "--requests", "/outputs/requests.json", "--steps", "20"],
            check=True,
            env=env,
        )
    subprocess.run(
        [
            RUN,
            "--evaluate",
            "--references",
            "/outputs/inputs",
            "--generated",
            "/outputs/generated",
            "--output",
            "/outputs/scoring",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
