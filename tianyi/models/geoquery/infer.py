"""Render and refine novel views of a prepared GeoQuery scene."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

CONFIG = Path(__file__).with_name("config.json")
TRAINER = "/opt/tianyi/geoquery/examples_geoquery/gsplat/train_geoquery_gsplat.py"


def render(scene, depth_root, output):
    config = json.loads(CONFIG.read_text())
    checkpoint = hf_hub_download(**config["checkpoint"])
    digest = hashlib.sha256()
    with Path(checkpoint).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != config["checkpoint_sha256"]:
        raise ValueError("GeoQuery checkpoint differs from the archived release")
    turbo = snapshot_download(**config["sd_turbo"])
    steps = str(config["steps"])
    subprocess.run(
        [
            sys.executable,
            TRAINER,
            "default",
            "--data-dir",
            str(scene),
            "--depth-dir",
            str(depth_root),
            "--result-dir",
            str(output),
            "--geoquery-ckpt",
            checkpoint,
            "--dataset-type",
            "mipnerf360",
            "--data-factor",
            "4",
            "--n-views",
            "9",
            "--window-size",
            "3",
            "--low-res-only",
            "--no-normalize-world-space",
            "--disable-viewer",
            "--max-steps",
            steps,
            "--eval-steps",
            steps,
            "--fix-steps",
            steps,
        ],
        env={**os.environ, "GEOQUERY_SD_TURBO": turbo},
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--depth-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.scene, args.depth_root, args.output)


if __name__ == "__main__":
    main()
