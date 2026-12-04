"""Fetch the public render archive and registered GSO reference meshes."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

import gdown

from evaluation.gso_geometry._dataset import GSO_SHA256, GSO_URL

FIXTURES = Path(__file__).with_name("gso_triposr") / "fixtures.json"


def rendering_archive():
    cache = Path.home() / ".cache/torch/gso"
    cache.mkdir(parents=True, exist_ok=True)
    return gdown.cached_download(
        GSO_URL,
        path=str(cache / "google_scanned_objects_renderings.zip"),
        hash="sha256:" + GSO_SHA256,
    )


def save_checked(path, data, digest):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected data for {path.name}")
    path.write_bytes(data)


def fetch_reference(row, directory):
    path = directory / "reference.obj"
    if not path.is_file():
        with urlopen(row["mesh_url"], timeout=90) as stream:
            save_checked(path, stream.read(), row["mesh_sha256"])
    return path
