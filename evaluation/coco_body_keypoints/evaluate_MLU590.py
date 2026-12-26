"""Evaluate the MLU590 OpenPose detector on 100 COCO val2017 images."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("annotators_openpose",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or Path("outputs") / args.model / "coco-keypoints-mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    runtime = [ROOT / "scripts/run_mlu590.sh", "--openpose", "-m"]
    subprocess.run(
        [*runtime, "evaluation.coco_body_keypoints.prepare"], env=env, check=True
    )
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
            "--requests",
            "/outputs/requests.json",
            "--output-dir",
            "/outputs",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [*runtime, "evaluation.coco_body_keypoints.score"], env=env, check=True
    )


if __name__ == "__main__":
    main()
