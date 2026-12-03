"""Reproduce the 100-image Inception Score evaluation for ScoreSDE VE Shapes3D."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = "scoresdeve_ema_shapes3d64"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs") / MODEL)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    for shard, seed in enumerate((59500, 59550)):
        subprocess.run(
            [
                ROOT / "tianyi/models" / MODEL / "run.sh",
                "--seed",
                str(seed),
                "--count",
                "50",
                "--output-dir",
                f"/outputs/generated/{shard}",
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [
            ROOT / "scripts/run_a100.sh",
            "a100-cu124",
            "/usr/bin/python3",
            "-m",
            "evaluation.inception_score._score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
