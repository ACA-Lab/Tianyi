"""Evaluate relative camera pose on CO3D-10 with MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("pi3", "pi3x"), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "co3d10_pose"
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/vggt:/opt/tianyi/benchmark-data",
    }
    evaluator = [
        ROOT / "scripts/run_muxic500.sh",
        "--cpu",
        "-m",
        "evaluation.co3d10_pose.evaluate",
    ]
    subprocess.run(
        [*evaluator, "prepare", "--work-dir", "/outputs"], env=env, check=True
    )
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh",
            "--requests",
            "/outputs/requests.json",
        ],
        env=env,
        check=True,
    )
    subprocess.run([*evaluator, "score", "--work-dir", "/outputs"], env=env, check=True)


if __name__ == "__main__":
    main()
