"""Generate and score the LTX 2.3 Ingredients author example."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/ltx23_ingredients/author"
    )
    output = parser.parse_args().output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    evaluator = [
        ROOT / "scripts/run_a100.sh",
        "a100-cu124-py310-cpu",
        "python",
        "-m",
        "evaluation.ltx_ingredients.benchmark",
    ]
    subprocess.run([*evaluator, "prepare"], env=env, check=True)
    subprocess.run(
        [
            ROOT / "tianyi/models/ltx23_ingredients/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run([*evaluator, "score"], env=env, check=True)


if __name__ == "__main__":
    main()
