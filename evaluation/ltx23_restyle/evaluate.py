"""Generate and score the frozen 100-pair ReStyle evaluation."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/ltx23_restyle")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    launch = ROOT / "scripts/run_a100.sh"
    if not args.score_only:
        subprocess.run(
            [
                launch,
                "a100-cu124-restyle-prep",
                "python",
                "-m",
                "evaluation.ltx23_restyle.prepare",
            ],
            env=env,
            check=True,
        )
        subprocess.run(
            [
                ROOT / "tianyi/models/ltx23_restyle/run.sh",
                "--requests",
                "/outputs/requests.jsonl",
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [
            launch,
            "a100-cu117-vbench-custom100",
            "python",
            "-m",
            "evaluation.ltx23_restyle.score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
