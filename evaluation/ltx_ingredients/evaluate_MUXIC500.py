"""Score LTX Ingredients videos on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = {
    "ltx23_ingredients": "ingredients",
    "ltx23_ingredients_multishot": "multishot",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=VARIANTS, default="ltx23_ingredients_multishot"
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "author"
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/transformers-4.57",
    }
    evaluator = [
        ROOT / "scripts/run_muxic500.sh",
        "--cpu",
        "-m",
        "evaluation.ltx_ingredients.benchmark",
        "--variant",
        VARIANTS[args.model],
    ]
    run = ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh"
    subprocess.run([*evaluator, "prepare"], env=env, check=True)
    subprocess.run([run, "--requests", "/outputs/requests.jsonl"], env=env, check=True)
    subprocess.run([*evaluator, "score"], env=env, check=True)


if __name__ == "__main__":
    main()
