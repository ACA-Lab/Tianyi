"""Run the OpenPose BODY_18 evaluation on the 100-image COCO val2017 subset."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/annotators_openpose")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    profile = [ROOT / "scripts/run_a100.sh", "a100-cu124-annotators"]
    subprocess.run(
        [
            *profile,
            "python",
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
                ROOT / "tianyi/models/annotators_openpose/run.sh",
                "--requests",
                "/outputs/requests.json",
                "--output-dir",
                "/outputs",
            ],
            check=True,
            env=env,
        )
    subprocess.run(
        [*profile, "python", "-m", "evaluation.coco_body_keypoints.score"],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
