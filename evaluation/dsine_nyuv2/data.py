"""Read selected NYUv2 frames, normals and camera intrinsics from the DSINE evaluation ZIP."""

import json
from pathlib import Path

import requests
import torch

from evaluation.zip_members import download_member

ARCHIVE = "https://drive.usercontent.google.com/download?id=1u6_-Zvg7ufKwlq0ManQgL-xJL_DwUCR_&export=download&confirm=t"
SUFFIXES = {"rgb": "img.png", "normal": "normal.png", "intrins": "intrins.npy"}


def frames(*roles, only=None):
    cache = Path(torch.hub.get_dir()) / "datasets" / "dsine-nyuv2"
    with (
        requests.Session() as session,
        Path(__file__).with_name("frames.jsonl").open() as rows,
    ):
        for line in rows:
            row = json.loads(line)
            index = row["index"]
            if only is not None and index != only:
                continue
            paths = []
            for role in roles:
                spec = row[role]
                name = f"{index:06d}_{SUFFIXES[role]}"
                url = f"{ARCHIVE}&offset={spec['offset']}"
                paths.append(download_member(session, url, name, spec, cache))
            yield index, paths
