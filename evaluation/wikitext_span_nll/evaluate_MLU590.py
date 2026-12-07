"""Evaluate T5 span denoising on WikiText-103 raw with MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("t5_v11_xl",), required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/wikitext_span_nll_MLU590"
    )
    args = parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--t5-span-nll",
            "-c",
            "from evaluation.wikitext_span_nll.score import main; "
            "main(model_package='tianyi.platforms.MLU_590')",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
