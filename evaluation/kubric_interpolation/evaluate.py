"""Run four-GPU Morphic inference and score the 15 frozen Kubric clips."""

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
        default=Path("outputs/morphic_frames_to_video/kubric15"),
    )
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    cpu = [
        ROOT / "scripts/run_a100.sh",
        "a100-cu124-py310-cpu",
        "python",
        "-m",
        "evaluation.kubric_interpolation._benchmark",
    ]
    subprocess.run([*cpu, "prepare"], env=env, check=True)
    subprocess.run(
        [
            ROOT / "tianyi/models/morphic_frames_to_video/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run([*cpu, "score"], env=env, check=True)


if __name__ == "__main__":
    main()
