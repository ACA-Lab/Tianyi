"""Download and score the class-matched GSO lamp and table fixtures."""

import hashlib
from pathlib import Path
from urllib.request import Request, urlopen

import trimesh
from scipy.spatial import cKDTree

SHARD = "https://huggingface.co/datasets/hugging-3d/google-scanned-objects/resolve/b944bf0e56d93c82652b8b7243187be237434ed4/data/gso-train-00000.tar"
FIXTURES = Path(__file__).with_name("fixtures.json")


def references(fixtures, output):
    output.mkdir(parents=True, exist_ok=True)
    for row in fixtures:
        target = output / row["mesh"]
        if target.is_file():
            continue
        start = row["offset"]
        end = start + row["bytes"] - 1
        request = Request(SHARD, headers={"Range": f"bytes={start}-{end}"})
        with urlopen(request, timeout=60) as stream:
            data = stream.read(row["bytes"])
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"Unexpected reference mesh: {target.name}")
        target.write_bytes(data)


def points(path, seed):
    mesh = trimesh.load(path, force="mesh", process=False)
    low, high = mesh.bounds
    mesh.vertices = (mesh.vertices - (low + high) / 2) / (high - low).max()
    return trimesh.sample.sample_surface(mesh, 10_000, seed=seed)[0]


def chamfer(generated, reference, seed):
    original = points(reference, seed)
    candidate = points(generated, seed)
    left = cKDTree(original).query(candidate, workers=4)[0]
    right = cKDTree(candidate).query(original, workers=4)[0]
    return float((left.mean() + right.mean()) / 2)
