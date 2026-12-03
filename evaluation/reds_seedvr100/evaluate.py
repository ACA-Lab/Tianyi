"""Evaluate SeedVR2 on 100 REDS validation images with a bicubic baseline."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import requests
import torch
from PIL import Image

from evaluation.reds_seedvr.data import ARCHIVES, RELEASE
from evaluation.reds_seedvr100.score import score
from evaluation.zip_members import download_member


def prepare(output):
    rows = Path(__file__).with_name("frames.jsonl").read_text().splitlines()
    cache = Path(torch.hub.get_dir()) / "datasets" / "reds-val100"
    for name in ("input", "reference", "bicubic"):
        (output / name).mkdir(exist_ok=True)
    with requests.Session() as session:
        for index, line in enumerate(rows):
            row = json.loads(line)
            name = f"sample_{index:03d}.png"
            for role, archive in ARCHIVES.items():
                source = download_member(
                    session,
                    f"{RELEASE}/{archive}.zip",
                    f"{role}/{name}",
                    row[role],
                    cache,
                )
                with Image.open(source) as image:
                    rgb = image.convert("RGB")
                    rgb.save(output / role / name)
                    if role == "input":
                        rgb.resize((1280, 720), Image.Resampling.BICUBIC).save(
                            output / "bicubic" / name
                        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("/outputs/seedvr2_reds100")
    )
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    prepare(output)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "tianyi.models.seedvr2_comfy_stills.infer",
            "--input",
            output / "input",
            "--output-dir",
            output / "restored",
        ],
        check=True,
    )
    score(output)


if __name__ == "__main__":
    main()
