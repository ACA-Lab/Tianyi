"""Evaluate spatial upscaling on 15 DAVIS validation windows on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("ltxv_spatial_upscaler",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = args.output_dir or Path("outputs") / args.model / "davis-spatial-mlu590"
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--imgedit",
            "-m",
            "evaluation.davis_spatial_upscale._score_MLU590",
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
