"""Evaluate 4× RGB super-resolution on 96 Commons portraits on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("aura_sr_v2",), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = args.output_dir or ROOT / "outputs" / args.model / "portrait-sr-mlu590"
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--aura-sr",
            "-c",
            "from evaluation.portrait_sr.score import main; "
            "main(model_package='tianyi.platforms.MLU_590')",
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
