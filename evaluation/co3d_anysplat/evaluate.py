"""Run the AnySplat four-view camera pose evaluation."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/co3d_anysplat")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    launcher = ROOT / "scripts/run_a100.sh"
    if not args.score_only:
        subprocess.run(
            [
                launcher,
                "a100-cu124-parquet19-cpu",
                "python",
                "-m",
                "evaluation.co3d_anysplat.prepare",
            ],
            env=env,
            check=True,
        )
        subprocess.run(
            [
                ROOT / "tianyi/models/anysplat/run.sh",
                "--requests",
                "/outputs/requests.jsonl",
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [
            launcher,
            "a100-cu124-anysplat-cpu",
            "python",
            "-m",
            "evaluation.co3d_anysplat.score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
