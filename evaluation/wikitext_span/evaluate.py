"""Evaluate single-span reconstruction on 100 WikiText-103 test examples."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    dest = (
        args.output_dir or (ROOT / "outputs" / args.model / "wikitext_span")
    ).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ROOT / "scripts/run_a100.sh",
            "a100-cu124-parquet19",
            "python",
            "-m",
            "evaluation.wikitext_span.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(dest)},
        check=True,
    )


if __name__ == "__main__":
    main()
