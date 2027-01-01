"""Generate captions for the 25 COCO val2014 images and score them."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def evaluate(benchmark, runner, output, *, generate_only=False, score_only=False):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not score_only:
        subprocess.run([*benchmark, "prepare"], env=env, check=True)
        subprocess.run(
            [runner, "--requests", "/outputs/requests.jsonl"], env=env, check=True
        )
    if not generate_only:
        subprocess.run([*benchmark, "score"], env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path)
    phases = parser.add_mutually_exclusive_group()
    phases.add_argument("--generate-only", action="store_true")
    phases.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    benchmark = [
        ROOT / "scripts/run_a100.sh",
        "a100-cu124-coco-caption",
        "python",
        "-m",
        "evaluation.coco_caption._benchmark",
    ]
    evaluate(
        benchmark,
        ROOT / "tianyi/models" / args.model / "run.sh",
        args.output_dir or ROOT / "outputs" / args.model / "coco_caption25",
        generate_only=args.generate_only,
        score_only=args.score_only,
    )


if __name__ == "__main__":
    main()
