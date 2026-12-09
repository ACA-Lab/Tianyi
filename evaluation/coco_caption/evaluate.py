"""Generate captions for the 25 COCO val2014 images and score them."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path)
    phases = parser.add_mutually_exclusive_group()
    phases.add_argument("--generate-only", action="store_true")
    phases.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = (
        args.output_dir or ROOT / "outputs" / args.model / "coco_caption25"
    ).resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    benchmark = [
        ROOT / "scripts/run_a100.sh",
        "a100-cu124-coco-caption",
        "python",
        "-m",
        "evaluation.coco_caption._benchmark",
    ]
    if not args.score_only:
        subprocess.run([*benchmark, "prepare"], env=env, check=True)
        subprocess.run(
            [
                ROOT / "tianyi/models" / args.model / "run.sh",
                "--requests",
                "/outputs/requests.jsonl",
            ],
            env=env,
            check=True,
        )
    if args.generate_only:
        return
    subprocess.run([*benchmark, "score"], env=env, check=True)


if __name__ == "__main__":
    main()
