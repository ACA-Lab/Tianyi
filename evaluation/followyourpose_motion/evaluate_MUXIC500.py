"""Generate the 32-frame demo and evaluate its motion profile on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/followyourpose/motion_muxic500",
    )
    parser.add_argument(
        "--phase", choices=["all", "prepare", "generate", "score"], default="all"
    )
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/followyourpose:/opt/tianyi/qr-art",
        "TIANYI_MUXI_OMP_NUM_THREADS": "2",
    }
    cpu = [ROOT / "scripts/run_muxic500.sh", "--cpu", "-m"]
    if args.phase in ("all", "prepare"):
        subprocess.run(
            [
                *cpu,
                "evaluation.followyourpose_motion.evaluate",
                "prepare",
                "--work-dir",
                "/outputs",
            ],
            env=env,
            check=True,
        )
    if args.phase in ("all", "generate"):
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/followyourpose/run.sh",
                "--pose-video",
                "/outputs/vis_ikun_pose2.mov",
                "--prompt",
                "A person dancing on a beach",
                "--seed",
                "33",
                "--output",
                "/outputs/generated.gif",
            ],
            env=env,
            check=True,
        )
    if args.phase in ("all", "score"):
        subprocess.run(
            [*cpu, "evaluation.followyourpose_motion._motion_MUXIC500"],
            env=env,
            check=True,
        )


if __name__ == "__main__":
    main()
