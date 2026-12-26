"""Evaluate Wav2Vec2 on LibriSpeech test-clean with MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("wav2vec2_base_960h",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "librispeech-mlu590"
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--wav2vec2",
            "-c",
            "from evaluation.librispeech_wer.score import main; main('tianyi.platforms.MLU_590')",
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
