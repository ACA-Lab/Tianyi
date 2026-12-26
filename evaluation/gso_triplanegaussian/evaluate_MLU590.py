"""Evaluate TriplaneGaussian on ten registered Google Scanned Objects."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["triplanegaussian"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (args.output_dir or ROOT / "outputs/gso_triplanegaussian").resolve()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    scorer = [
        ROOT / "scripts/run_mlu590.sh",
        "--triplanegaussian-score",
        "-m",
        "evaluation.gso_triplanegaussian.benchmark",
    ]
    subprocess.run([*scorer, "prepare"], check=True, env=env)
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
            "--manifest",
            "/outputs/cases.json",
        ],
        check=True,
        env=env,
    )
    subprocess.run([*scorer, "score"], check=True, env=env)


if __name__ == "__main__":
    main()
