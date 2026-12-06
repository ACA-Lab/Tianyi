"""Evaluate SAM segmentation adherence on 100 COCO conditions on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, choices=("sam_segmentation_controlnet",)
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "coco_sam100-mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    benchmark = [
        ROOT / "scripts/run_mlu590.sh",
        "--sam-segmentation",
        "-m",
        "evaluation.coco_sam_segmentation._benchmark_MLU590",
    ]
    model = ROOT / "tianyi/platforms/MLU_590" / args.model
    subprocess.run([*benchmark, "prepare"], check=True, env=env)
    subprocess.run(
        [model / "run.sh", "--requests", "/outputs/requests.jsonl"], check=True, env=env
    )
    subprocess.run([*benchmark, "score"], check=True, env=env)


if __name__ == "__main__":
    main()
