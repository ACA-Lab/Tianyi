"""Fetch the IBRNet tableware rendering and its original Google Scanned Objects mesh."""

import hashlib
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import gdown
import requests
from PIL import Image

from evaluation.gso_geometry._dataset import GSO_SHA256, GSO_URL


def prepare(output):
    fixture = json.loads(Path(__file__).with_name("fixture.json").read_text())
    output.mkdir(parents=True, exist_ok=True)
    cache = Path.home() / ".cache/torch/gso"
    cache.mkdir(parents=True, exist_ok=True)
    archive = gdown.cached_download(
        GSO_URL,
        path=str(cache / "google_scanned_objects_renderings.zip"),
        hash="sha256:" + GSO_SHA256,
    )
    with ZipFile(archive) as source:
        rgb = source.read(fixture["rgb_member"])
        mask = source.read(fixture["mask_member"])
    response = requests.get(fixture["mesh_url"], timeout=90)
    response.raise_for_status()
    image, mesh = output / "input.png", output / "model.obj"
    for name, data, expected in [
        ("rendering", rgb, fixture["rgb_sha256"]),
        ("mask", mask, fixture["mask_sha256"]),
        ("mesh", response.content, fixture["mesh_sha256"]),
    ]:
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected content for {name}")
    with Image.open(BytesIO(rgb)) as source, Image.open(BytesIO(mask)) as alpha:
        rgba = source.convert("RGB")
        rgba.putalpha(alpha.convert("L"))
        rgba.save(image)
    mesh.write_bytes(response.content)
    return image, mesh, fixture["gt_transform"]
