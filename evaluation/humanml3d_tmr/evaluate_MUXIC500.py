"""Run the HumanML3D-272 text-to-motion evaluation on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MOTIONSTREAMER = "/opt/tianyi/motionstreamer"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/motionstreamer"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    cpu_env = {
        **env,
        "TIANYI_MUXI_PYTHONPATH": (
            f"{MOTIONSTREAMER}/src/Evaluator_272:{MOTIONSTREAMER}/src:"
            f"{MOTIONSTREAMER}/deps:/opt/tianyi/da3"
        ),
    }
    score = [
        ROOT / "scripts/run_muxic500.sh",
        "--cpu",
        "-m",
        "evaluation.humanml3d_tmr.score",
    ]
    subprocess.run([*score, "--prepare"], env=cpu_env, check=True)
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/motionstreamer/run.sh",
                "--requests",
                "/outputs/requests.json",
                "--output-dir",
                "/outputs/generated",
            ],
            env=env,
            check=True,
        )
    subprocess.run(score, env=cpu_env, check=True)


if __name__ == "__main__":
    main()
