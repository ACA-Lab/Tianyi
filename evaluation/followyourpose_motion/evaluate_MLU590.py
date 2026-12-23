"""Compare motion in the author pose video and the MLU590 animation."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["followyourpose"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "motion-mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    evaluate = [
        ROOT / "scripts/run_mlu590.sh",
        "--followyourpose-score",
        "-m",
        "evaluation.followyourpose_motion.evaluate",
    ]
    subprocess.run(
        [*evaluate, "prepare", "--work-dir", "/outputs"], env=env, check=True
    )
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
            "--pose-video",
            "/outputs/vis_ikun_pose2.mov",
            "--prompt",
            "A person dancing on a beach",
            "--seed",
            "42",
            "--output",
            "/outputs/generated.gif",
        ],
        env=env,
        check=True,
    )
    subprocess.run([*evaluate, "score", "--work-dir", "/outputs"], env=env, check=True)


if __name__ == "__main__":
    main()
