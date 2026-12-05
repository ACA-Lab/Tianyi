"""Generate DiGIT images and score the class-balanced ImageNetV2 split."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.imagenetv2_image_variations.prepare import ARCHIVE
from evaluation.tar_images import fetch_images

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).with_name("images.jsonl")


def prepare(output):
    rows = [json.loads(line) for line in FIXTURES.read_text().splitlines()]
    images = fetch_images(ARCHIVE, rows, output / "dataset")
    for row, source in zip(rows, images, strict=True):
        category = int(source.parent.name)
        target = output / row["role"] / f"{category:04d}" / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.hardlink_to(source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/digit_imagenetv2")
    )
    args = parser.parse_args()

    output = args.output_dir.resolve()
    prepare(output)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    subprocess.run(
        [
            ROOT / "tianyi/models/digit/run.sh",
            "--input-dir",
            "/outputs/input",
            "--output-dir",
            "/outputs/generated",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_a100.sh",
            "a100-cu124-digit",
            "python",
            "-m",
            "evaluation.digit_imagenetv2.score",
        ],
        env={**env, "GPU_ID": env.get("GPU_ID", "0").split(",")[0]},
        check=True,
    )


if __name__ == "__main__":
    main()
