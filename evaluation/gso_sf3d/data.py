"""Prepare view-zero RGBA inputs and the corresponding Google Scanned Objects meshes."""

import hashlib
import io
import json
import os
from pathlib import Path
from zipfile import ZipFile

import gdown
import numpy as np
import requests
from PIL import Image

from evaluation.gso_geometry._dataset import GSO_SHA256, GSO_URL


def prepare(output):
    cache = Path(os.environ.get("TORCH_HOME", Path.home() / ".cache/torch")) / "gso"
    cache.mkdir(parents=True, exist_ok=True)
    filename = gdown.cached_download(
        GSO_URL,
        path=str(cache / "google_scanned_objects_renderings.zip"),
        hash="sha256:" + GSO_SHA256,
    )
    fixtures = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    with ZipFile(filename) as archive:
        for fixture in fixtures:
            key = fixture["object_key"]
            folder = output / key.rsplit("/", 1)[-1]
            folder.mkdir(parents=True, exist_ok=True)
            with Image.open(io.BytesIO(archive.read(f"{key}/rgb/000000.png"))) as rgb:
                image = rgb.convert("RGB")
            with Image.open(
                io.BytesIO(archive.read(f"{key}/depth/000000.png"))
            ) as depth:
                image.putalpha(
                    Image.fromarray((np.asarray(depth) > 0).astype("uint8") * 255)
                )
            image_path = folder / "input.png"
            image.save(image_path)
            reference = folder / "reference.obj"
            if not reference.is_file():
                response = requests.get(fixture["mesh_url"], timeout=90)
                response.raise_for_status()
                if (
                    hashlib.sha256(response.content).hexdigest()
                    != fixture["mesh_sha256"]
                ):
                    raise ValueError(f"Reference mesh differs for {key}")
                reference.write_bytes(response.content)
            yield key, image_path, reference
