"""Fetch the public render archive and registered GSO reference meshes."""

import hashlib
import json
import os
from contextlib import ExitStack
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import gdown

from evaluation.gso_geometry._dataset import GSO_SHA256, GSO_URL

FIXTURES = Path(__file__).with_name("gso_triposr") / "fixtures.json"


def rendering_archive(cache=None):
    if cache is None:
        cache = Path(os.environ.get("TORCH_HOME", Path.home() / ".cache/torch")) / "gso"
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


def prepare_rgb(output, fixtures, *, cache=None):
    with ExitStack() as stack:
        archive = None
        for row in fixtures:
            key = row["object_key"]
            directory = output / key.rsplit("/", 1)[-1]
            directory.mkdir(parents=True, exist_ok=True)
            image = directory / "input.png"
            digest = row["rgb_sha256"]
            if (
                not image.is_file()
                or hashlib.sha256(image.read_bytes()).hexdigest() != digest
            ):
                if archive is None:
                    archive = stack.enter_context(ZipFile(rendering_archive(cache)))
                rgb = archive.read(f"{key}/rgb/000000.png")
                save_checked(image, rgb, digest)
            yield row, directory


def prepare_registered_rgb(output, count):
    fixtures = json.loads(FIXTURES.read_text())
    indexed = [
        (index, row) for index, row in enumerate(fixtures) if "gt_transform" in row
    ][:count]
    for (index, _), (row, directory) in zip(
        indexed, prepare_rgb(output, [row for _, row in indexed])
    ):
        fetch_reference(row, directory)
        yield index, row, directory
