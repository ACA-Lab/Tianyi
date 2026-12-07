"""Evaluate greedy span reconstruction on WikiText-103 with MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("t5_v11_xxl", "umt5_xxl"), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs/wikitext_span_MLU590" / args.model
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--t5-span",
            "-c",
            "from evaluation.wikitext_span.score import main; "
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
