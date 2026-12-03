"""Read REDS validation sequence 027 from the published bicubic and sharp archives."""

import json
from pathlib import Path

import requests
import torch

from evaluation.zip_members import download_member

RELEASE = "https://huggingface.co/datasets/snah/REDS/resolve/62dc25d16e6f43d2214f1b365023abda86f7a0ae"
ARCHIVES = {"input": "val_sharp_bicubic", "reference": "val_sharp"}


def frame_paths(role):
    url = f"{RELEASE}/{ARCHIVES[role]}.zip"
    cache = Path(torch.hub.get_dir()) / "datasets" / "reds-val027"
    paths = []
    with (
        requests.Session() as session,
        Path(__file__).with_name("frames.jsonl").open() as rows,
    ):
        for line in rows:
            record = json.loads(line)
            name = f"{role}/{record['index']:08d}.png"
            paths.append(download_member(session, url, name, record[role], cache))
    return paths
