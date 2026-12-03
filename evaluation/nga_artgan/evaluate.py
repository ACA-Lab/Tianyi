"""Generate 10,000 ArtGAN paintings and score them against the frozen NGA subset."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/artgan/nga"))
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    subprocess.run(
        [
            ROOT / "tianyi/models/artgan/run.sh",
            "--seed",
            "42",
            "--count",
            "10000",
            "--output-dir",
            "/outputs/generated",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_a100.sh",
            "a100-cu124-huggingnft",
            "python",
            "-m",
            "evaluation.nga_artgan._score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
