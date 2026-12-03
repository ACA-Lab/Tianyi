"""Generate and score the 100 COCO-derived SAM conditions."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "tianyi/models/sam_segmentation_controlnet"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs") / MODEL.name / "coco_sam100",
    )
    output = parser.parse_args().output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    benchmark = [
        ROOT / "scripts/run_a100.sh",
        "a100-cu124-diffusers036-tr457",
        "python",
        "-m",
        "evaluation.coco_sam_segmentation._benchmark",
    ]
    subprocess.run([*benchmark, "prepare"], check=True, env=env)
    subprocess.run(
        [MODEL / "run.sh", "--requests", "/outputs/requests.jsonl"], check=True, env=env
    )
    subprocess.run([*benchmark, "score"], check=True, env=env)


if __name__ == "__main__":
    main()
