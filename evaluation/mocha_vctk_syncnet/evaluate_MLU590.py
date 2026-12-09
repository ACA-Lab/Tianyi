"""Prepare, generate and score the 15 frozen MoCha speech clips."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCORER = "evaluation.mocha_vctk_syncnet.evaluate"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["mocha_demo"], default="mocha_demo")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/mocha_demo/vctk15-mlu590")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    score = [
        ROOT / "scripts/run_mlu590.sh",
        "--mocha-score",
        "-m",
        SCORER,
        "--work-dir",
        "/outputs",
    ]
    if not args.score_only:
        subprocess.run([*score, "--prepare"], env=env, check=True)
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MLU_590/mocha_demo/run.sh",
                "--requests",
                "/outputs/requests.jsonl",
            ],
            env=env,
            check=True,
        )
    subprocess.run(score, env=env, check=True)


if __name__ == "__main__":
    main()
