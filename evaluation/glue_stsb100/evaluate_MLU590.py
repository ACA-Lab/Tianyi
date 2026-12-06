"""Evaluate the XLabs FLUX text encoder on the STS-B 100-pair subset."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["xlabs_xflux_text_encoders"], required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "glue-stsb100-mlu590"
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--xflux-text",
            "-c",
            "from evaluation.glue_stsb100.score import main; "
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
