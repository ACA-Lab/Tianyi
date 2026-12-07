"""Generate 53 seeded portraits and evaluate their Clean-FID distribution."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def evaluate(launcher, scorer, default_output, *, scorer_env=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(default_output))
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    fixtures = json.loads(Path(__file__).with_name("references.json").read_text())
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    subprocess.run(
        [
            launcher,
            "--seed",
            "42",
            "--count",
            str(len(fixtures)),
            "--output-dir",
            "/outputs/generated",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [*scorer, "-m", "evaluation.obama_portraits._score"],
        env={**env, **(scorer_env or {})},
        check=True,
    )


if __name__ == "__main__":
    evaluate(
        ROOT / "tianyi/models/obama_ddpm/run.sh",
        [ROOT / "scripts/run_a100.sh", "a100-cu124-py310", "python3"],
        "outputs/obama_ddpm",
    )
