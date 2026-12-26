"""Evaluate the Emu3.5 tokenizer on 100 labeled NYUv2 RGB frames on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("emu35_vision_tokenizer",), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "nyuv2-mlu590"
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--emu35-vision-tokenizer",
            "-m",
            "evaluation.nyuv2_reconstruction.score",
            "--model",
            args.model,
            "--model-package",
            "tianyi.platforms.MLU_590",
            "--output-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
