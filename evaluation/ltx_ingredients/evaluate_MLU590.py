"""Generate and score the LTX Ingredients multishot example on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, choices=("ltx23_ingredients_multishot",)
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = (
        args.output_dir or Path("outputs") / args.model / "author-mlu590"
    ).resolve()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    runner = ROOT / "scripts/run_mlu590.sh"
    benchmark = ["-m", "evaluation.ltx_ingredients.benchmark", "--variant", "multishot"]
    launcher = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    subprocess.run([runner, *benchmark, "prepare"], env=env, check=True)
    subprocess.run(
        [launcher, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run([runner, "--clip-cpu", *benchmark, "score"], env=env, check=True)


if __name__ == "__main__":
    main()
