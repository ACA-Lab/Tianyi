"""Evaluate text-to-motion retrieval on the 15-caption HumanML3D-272 subset."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "tianyi/platforms/Ascend_910B/motionstreamer"
SOURCE = "/opt/tianyi/motionstreamer"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/motionstreamer-ascend910b"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_ASCEND_PYTHONPATH": (
            f"{SOURCE}/src/Evaluator_272:{SOURCE}/src:{SOURCE}/deps:"
            "/opt/sdxl030:/opt/tianyi/wam:/opt/wan"
        ),
    }
    score = [ROOT / "scripts/run_ascend910b.sh", "-m", "evaluation.humanml3d_tmr.score"]
    subprocess.run([*score, "--prepare"], env=env, check=True)
    if not args.score_only:
        subprocess.run(
            [
                MODEL / "run.sh",
                "--requests",
                "/outputs/requests.json",
                "--output-dir",
                "/outputs/generated",
            ],
            env=env,
            check=True,
        )
    subprocess.run(score, env=env, check=True)


if __name__ == "__main__":
    main()
