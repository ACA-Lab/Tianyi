"""Fetch the five IBRNet GSO views and their registered reference meshes."""

import hashlib
import json
import os
from pathlib import Path
from zipfile import ZipFile

import gdown
import requests

from evaluation.gso_geometry._dataset import GSO_SHA256, GSO_URL


def prepare(output):
    cache = Path(os.environ.get("TORCH_HOME", Path.home() / ".cache/torch")) / "gso"
    cache.mkdir(parents=True, exist_ok=True)
    archive_path = gdown.cached_download(
        GSO_URL,
        path=str(cache / "google_scanned_objects_renderings.zip"),
        hash="sha256:" + GSO_SHA256,
    )
    fixtures = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    with ZipFile(archive_path) as archive:
        for fixture in fixtures:
            folder = output / fixture["object_key"].rsplit("/", 1)[-1]
            folder.mkdir(parents=True, exist_ok=True)
            image = folder / "input.png"
            image.write_bytes(archive.read(f"{fixture['object_key']}/rgb/000000.png"))
            reference = folder / "reference.obj"
            if not reference.is_file():
                with requests.get(fixture["mesh_url"], timeout=90) as response:
                    response.raise_for_status()
                    if (
                        hashlib.sha256(response.content).hexdigest()
                        != fixture["mesh_sha256"]
                    ):
                        raise ValueError(
                            f"Mesh content differs for {fixture['object_key']}"
                        )
                    reference.write_bytes(response.content)
            yield fixture, image, reference
