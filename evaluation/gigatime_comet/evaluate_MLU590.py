"""Evaluate GigaTIME on the author's 50 paired H&E and COMET patches."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["gigatime"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = (args.output_dir or ROOT / "outputs/gigatime/comet").resolve()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    benchmark = [
        ROOT / "scripts/run_mlu590.sh",
        "--gigatime-score",
        "-m",
        "evaluation.gigatime_comet.benchmark",
    ]
    subprocess.run([*benchmark, "prepare"], check=True, env=env)
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
            "--image-dir",
            "/outputs/images",
            "--output-dir",
            "/outputs/predictions",
        ],
        check=True,
        env=env,
    )
    subprocess.run([*benchmark, "score"], check=True, env=env)


if __name__ == "__main__":
    main()
