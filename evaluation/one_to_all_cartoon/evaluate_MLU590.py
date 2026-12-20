"""Score subject similarity on the 12 One-to-All cartoon pairs."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONTAINER = ROOT / "scripts/run_mlu590.sh"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["one_to_all_14b"], required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/one_to_all_14b")
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    run = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    subprocess.run(
        [
            CONTAINER,
            "--one-to-all-cartoon-pose",
            "-m",
            "evaluation.one_to_all_cartoon._prepare",
        ],
        env=env,
        check=True,
    )
    subprocess.run([run, "--requests", "/outputs/requests.jsonl"], env=env, check=True)
    subprocess.run(
        [
            CONTAINER,
            "--one-to-all-cartoon-score",
            "-m",
            "evaluation.one_to_all_cartoon._score_MLU590",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
