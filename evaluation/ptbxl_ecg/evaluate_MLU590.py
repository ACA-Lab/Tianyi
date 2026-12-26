"""Generate and score 100 synthetic ECGs against PTB-XL on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = "deepfake_ecg"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=(MODEL,))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (args.output_dir or ROOT / "outputs" / MODEL / "ptbxl-mlu590").resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590" / MODEL / "run.sh",
            "--count",
            "100",
            "--output-dir",
            "/outputs/generated",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--deepfake-ecg",
            "-m",
            "evaluation.ptbxl_ecg.score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
