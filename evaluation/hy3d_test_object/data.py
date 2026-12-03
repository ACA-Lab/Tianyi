"""Read the first rendered object and matching watertight mesh in HY3D-Bench test chunk 1263."""

import json
from pathlib import Path

import numpy as np

from evaluation.tar_images import fetch_images


def prepare(views, output):
    fixture = json.loads(Path(__file__).with_name("fixture.json").read_text())
    files = {}
    for group, member in fixture["members"].items():
        url = f"https://huggingface.co/datasets/tencent/HY3D-Bench/resolve/{fixture['revision']}/full/test/{group}/chunk_1263.tar.gz"
        files[group] = fetch_images(url, [member], output)[0]
    paths = {}
    with np.load(files["images"]) as rendering:
        for label, name in views.items():
            path = output / name
            path.write_bytes(rendering[name].tobytes())
            paths[label] = path
    return paths, files["water_tight_meshes"]
