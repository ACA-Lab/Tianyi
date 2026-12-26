"""Evaluate OpenPose BODY_18 on the 100-image COCO val2017 subset."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/annotators_openpose_muxic500")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/coco-keypoints",
    }
    cpu = [ROOT / "scripts/run_muxic500.sh", "--cpu", "-m"]
    prepare = [*cpu, "evaluation.coco_body_keypoints.prepare"]
    if args.score_only:
        prepare.append("--annotations-only")
    subprocess.run(prepare, env=env, check=True)
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/annotators_openpose/run.sh",
                "--requests",
                "/outputs/requests.json",
                "--output-dir",
                "/outputs",
            ],
            env=env,
            check=True,
        )
    subprocess.run([*cpu, "evaluation.coco_body_keypoints.score"], env=env, check=True)


if __name__ == "__main__":
    main()
