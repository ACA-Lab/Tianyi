"""Fetch the IBRNet tableware rendering and its original Google Scanned Objects mesh."""

import hashlib
import io
import json
import os
from pathlib import Path
from zipfile import ZipFile

import gdown
import requests
from PIL import Image

from evaluation.gso_geometry._dataset import GSO_SHA256, GSO_URL


def prepare(output, *, with_alpha=False):
    fixture = json.loads(Path(__file__).with_name("fixture.json").read_text())
    output.mkdir(parents=True, exist_ok=True)
    cache = Path(os.environ.get("TORCH_HOME", Path.home() / ".cache/torch")) / "gso"
    cache.mkdir(parents=True, exist_ok=True)
    archive = gdown.cached_download(
        GSO_URL,
        path=str(cache / "google_scanned_objects_renderings.zip"),
        hash="sha256:" + GSO_SHA256,
    )
    with ZipFile(archive) as source:
        rgb = source.read(fixture["rgb_member"])
        if with_alpha:
            mask = source.read(fixture["mask_member"])
    response = requests.get(fixture["mesh_url"], timeout=90)
    response.raise_for_status()
    image, mesh = output / "input.png", output / "model.obj"
    for path, data, expected in [
        (image, rgb, fixture["rgb_sha256"]),
        (mesh, response.content, fixture["mesh_sha256"]),
    ]:
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected content for {path.name}")
    if with_alpha:
        if hashlib.sha256(mask).hexdigest() != fixture["mask_sha256"]:
            raise ValueError("Unexpected content for mask")
        with (
            Image.open(io.BytesIO(rgb)) as source,
            Image.open(io.BytesIO(mask)) as alpha,
        ):
            rgba = source.convert("RGB")
            rgba.putalpha(alpha.convert("L"))
            rgba.save(image)
    else:
        image.write_bytes(rgb)
    mesh.write_bytes(response.content)
    return image, mesh, fixture["gt_transform"]
