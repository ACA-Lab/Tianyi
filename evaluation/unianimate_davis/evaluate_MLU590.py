"""Measure pose alignment for UniAnimate-DiT on the three DAVIS clips."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("unianimate_dit",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "davis-mlu590"
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    pose = [
        ROOT / "scripts/run_mlu590.sh",
        "--unianimate-pose",
        "-m",
        "evaluation.unianimate_davis.protocol",
    ]
    runner = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    subprocess.run([*pose, "prepare"], env=env, check=True)
    subprocess.run(
        [runner, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run([*pose, "score"], env=env, check=True)


if __name__ == "__main__":
    main()
