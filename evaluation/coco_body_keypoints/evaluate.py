"""Run the OpenPose BODY_18 evaluation on the 100-image COCO val2017 subset."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def evaluate(runner, model, output_name, **environment):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs") / output_name
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **environment, "TIANYI_OUTPUT_DIR": str(output)}
    subprocess.run(
        [
            *runner,
            "-m",
            "evaluation.coco_body_keypoints.prepare",
            *(["--annotations-only"] if args.score_only else []),
        ],
        check=True,
        env=env,
    )
    if not args.score_only:
        subprocess.run(
            [
                model,
                "--requests",
                "/outputs/requests.json",
                "--output-dir",
                "/outputs",
            ],
            check=True,
            env=env,
        )
    subprocess.run(
        [*runner, "-m", "evaluation.coco_body_keypoints.score"],
        check=True,
        env=env,
    )


def main():
    evaluate(
        [ROOT / "scripts/run_a100.sh", "a100-cu124-annotators", "python"],
        ROOT / "tianyi/models/annotators_openpose/run.sh",
        "annotators_openpose",
    )


if __name__ == "__main__":
    main()
