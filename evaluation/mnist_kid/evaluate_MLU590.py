"""Evaluate DDPM MNIST on MLU590 using the A100 feature classifier."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = "ddpm_mnist"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=(MODEL,))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or Path("outputs") / MODEL / "kid100_mlu590"
    if not (output / "classifier.pt").is_file():
        parser.error(f"Missing {output / 'classifier.pt'}. See the model README.")

    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590" / MODEL / "run.sh",
            "--seed",
            "42",
            "--count",
            "100",
            "--output-dir",
            "/outputs/images",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--ddpm",
            "-m",
            "evaluation.mnist_kid._score_MLU590",
            "--images",
            "/outputs/images",
            "--count",
            "100",
            "--classifier",
            "/outputs/classifier.pt",
            "--output-dir",
            "/outputs",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
