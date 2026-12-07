"""Evaluate ControlNet Union ProMax on the MultiGen depth subset with MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("controlnet_union_promax",), required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/controlnet_union_promax-mlu590",
    )
    args = parser.parse_args()
    runner = ROOT / "scripts/run_mlu590.sh"
    model = ROOT / "tianyi/platforms/MLU_590" / args.model
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    commands = (
        (runner, "--cpu-image-metrics", "-m", "evaluation.multigen_depth._dataset"),
        (model / "run.sh", "--requests", "/outputs/requests.jsonl"),
        (runner, "--controlnet-union", "-m", "evaluation.multigen_depth._score_MLU590"),
    )
    for command in commands:
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
