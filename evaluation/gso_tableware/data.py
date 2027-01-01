"""Fetch the IBRNet tableware rendering and its original Google Scanned Objects mesh."""

import io
import json
from pathlib import Path
from zipfile import ZipFile

import requests
from PIL import Image

from evaluation.gso_registered_data import rendering_archive


def prepare(output, *, with_alpha=False):
    fixture = json.loads(Path(__file__).with_name("fixture.json").read_text())
    output.mkdir(parents=True, exist_ok=True)
    with ZipFile(rendering_archive()) as source:
        rgb = source.read(fixture["rgb_member"])
        if with_alpha:
            mask = source.read(fixture["mask_member"])
    response = requests.get(fixture["mesh_url"], timeout=90)
    response.raise_for_status()
    image, mesh = output / "input.png", output / "model.obj"
    if with_alpha:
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
