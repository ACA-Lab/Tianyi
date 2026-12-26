"""Run the MonST3R NYUv2 repeated-frame evaluation on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("monst3r",), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    default = ROOT / "outputs" / args.model / "nyuv2_repeated_frame"
    output = (args.output_dir or default).resolve()
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--monst3r",
            "-c",
            "from evaluation.nyuv2_repeated_frame.score import main; "
            "from tianyi.platforms.MLU_590.precision import set_precision; "
            'set_precision(); main(device="mlu:0")',
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output)},
        check=True,
    )


if __name__ == "__main__":
    main()
