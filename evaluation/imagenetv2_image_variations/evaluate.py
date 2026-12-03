"""Generate and score the 100 ImageNetV2 input images."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "tianyi/models/sd_image_variations"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs") / MODEL.name / "imagenetv2_variations100",
    )
    output = parser.parse_args().output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    benchmark = [
        ROOT / "scripts/run_a100.sh",
        "a100-cu124-py310",
        "python",
        "-m",
    ]
    subprocess.run(
        [*benchmark, "evaluation.imagenetv2_image_variations.prepare"],
        check=True,
        env=env,
    )
    subprocess.run(
        [MODEL / "run.sh", "--requests", "/outputs/requests.jsonl"], check=True, env=env
    )
    subprocess.run(
        [*benchmark, "evaluation.imagenetv2_image_variations.score"],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
