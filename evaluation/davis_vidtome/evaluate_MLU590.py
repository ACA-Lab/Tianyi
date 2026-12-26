"""Evaluate VidToMe on the 15 fixed DAVIS clips with MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("vidtome",), required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/vidtome/davis")
    )
    args = parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--vidtome",
            "-c",
            "from evaluation.davis_vidtome.score import main; "
            "main(model_package='tianyi.platforms.MLU_590', device='mlu')",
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
