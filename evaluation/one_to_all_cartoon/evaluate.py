"""Run the 12-pair One-to-All cartoon subject-similarity benchmark."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/one_to_all_14b")
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    run = ROOT / "scripts/run_a100.sh"
    subprocess.run(
        [
            run,
            "a100-cu124-one-to-all-cpu",
            "python",
            "-m",
            "evaluation.one_to_all_cartoon._prepare",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "tianyi/models/one_to_all_14b/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            run,
            "a100-cu117-vbench",
            "python",
            "-m",
            "evaluation.one_to_all_cartoon._score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
