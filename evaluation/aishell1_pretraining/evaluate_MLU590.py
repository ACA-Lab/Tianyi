"""Evaluate Chinese Wav2Vec2 Base on the AISHELL-1 subset with MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("chinese_wav2vec2_base",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "aishell1-mlu590"
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--wav2vec2",
            "-m",
            "evaluation.aishell1_pretraining._score_MLU590",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
