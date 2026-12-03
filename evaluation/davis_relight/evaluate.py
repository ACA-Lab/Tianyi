"""Generate and score the five DAVIS directional relighting clips on an A100."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["ltx23_relight"], required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/ltx23_relight/davis_relight"
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    for profile, stage in (
        ("a100-cu124-davis-restoration", "generate"),
        ("a100-cu124", "score"),
    ):
        subprocess.run(
            [
                ROOT / "scripts/run_a100.sh",
                profile,
                "python3",
                "-m",
                f"evaluation.davis_relight.{stage}",
                "--output-dir",
                "/outputs",
            ],
            env=env,
            check=True,
        )


if __name__ == "__main__":
    main()
