"""Evaluate One-to-All 1.3B on 15 fixed DAVIS validation clips."""

import argparse
import json
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SAMPLES = json.loads((HERE / "fixtures.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["one_to_all_13b"], required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/one_to_all_13b")
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    evaluation = [
        ROOT / "scripts/run_mlu590.sh",
        "--one-to-all-pose",
        "-m",
    ]
    subprocess.run(
        [*evaluation, "evaluation.one_to_all_davis._prepare"], env=env, check=True
    )
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590/one_to_all_13b/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [*evaluation, "evaluation.one_to_all_davis._score"], env=env, check=True
    )


if __name__ == "__main__":
    main()
