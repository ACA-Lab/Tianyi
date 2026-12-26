"""Evaluate Pi3 or Pi3X on CO3D-10 with MLU590."""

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
    default = ROOT / "outputs" / args.model / "co3d10_pose"
    output = (args.output_dir or default).resolve()
    output.mkdir(parents=True, exist_ok=True)
    launcher = [ROOT / "scripts/run_mlu590.sh", "--pi3", "-m"]
    score = ["evaluation.co3d10_pose.evaluate"]
    work_dir = ["--work-dir", "/outputs"]
    model = f"tianyi.platforms.MLU_590.{args.model}.infer"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    subprocess.run([*launcher, *score, "prepare", *work_dir], env=env, check=True)
    subprocess.run(
        [*launcher, model, "--requests", "/outputs/requests.json"], env=env, check=True
    )
    subprocess.run([*launcher, *score, "score", *work_dir], env=env, check=True)


if __name__ == "__main__":
    main()
