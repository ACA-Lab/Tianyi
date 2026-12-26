"""Evaluate FLUX.2 reconstruction on 42 Wikimedia Commons portraits on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("flux2_small_decoder",), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (
        args.output_dir or ROOT / "outputs" / args.model / "commons-football-mlu590"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--flux2-small-decoder",
            "-m",
            "evaluation.commons_football_reconstruction.score",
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
