"""Download the archived ten-video subset of the authors' Pexels evaluation data."""

import csv
import hashlib
from pathlib import Path
from urllib.request import urlopen

import torch


def download(root, row):
    target = root / row["name"]
    if target.exists():
        data = target.read_bytes()
    else:
        with urlopen(row["url"], timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"Unexpected content for {target.name}")
    if not target.exists():
        target.write_bytes(data)


def prepare(root):
    with Path(__file__).with_name("files.csv").open(newline="") as file:
        tracks, *videos = list(csv.DictReader(file))
    video_dir = root / "pexels"
    video_dir.mkdir(parents=True, exist_ok=True)
    download(root, tracks)
    for row in videos:
        download(video_dir, row)
    annotations = torch.load(
        root / tracks["name"], map_location="cpu", weights_only=True
    )
    subset = {
        Path(row["name"]).stem.removeprefix("original-"): annotations[
            Path(row["name"]).stem.removeprefix("original-")
        ]
        for row in videos
    }
    torch.save(subset, root / "tracks.pt")


if __name__ == "__main__":
    prepare(Path("/outputs/dataset"))
