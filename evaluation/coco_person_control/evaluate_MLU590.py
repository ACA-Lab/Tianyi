"""Evaluate SDXL ControlNet on 100 COCO validation images with MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        choices=(
            "diffusers_canny_sdxl",
            "diffusers_depth_sdxl",
            "diffusers_zoe_depth_sdxl",
            "xinsir_canny_sdxl",
            "xinsir_openpose_sdxl",
            "xinsir_union_sdxl",
        ),
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "coco-control-mlu590"
    zoe = args.model == "diffusers_zoe_depth_sdxl"
    condition_device = "cpu" if zoe else "mlu:0"
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--sdxl-zoe" if zoe else "--sdxl-controlnet",
            "-c",
            "from tianyi.platforms.MLU_590.controlnet import configure; configure(); "
            "from evaluation.coco_person_control.score import main; "
            f"main('tianyi.platforms.MLU_590', 'mlu:0', condition_device='{condition_device}')",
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
