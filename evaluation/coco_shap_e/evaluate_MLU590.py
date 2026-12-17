"""Evaluate Shap-E Img2Img on 25 COCO images with one MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["shap_e_img2img"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or Path("outputs/MLU_590") / args.model / "coco_shap_e"
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--ip-composition",
            "-m",
            "evaluation.coco_shap_e._run_mlu",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
