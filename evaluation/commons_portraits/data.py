"""Load the 96 face crops from the 2025 Wikimedia Commons portrait evaluation."""

import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests
from PIL import Image, ImageOps

SOURCES = Path(__file__).with_name("sources.jsonl")


def references(
    sources=SOURCES,
    cache_name="commons2025-portraits",
    *,
    positions=None,
    crop_size=512,
    exif_transpose=False,
):
    cache = Path.home() / ".cache/torch/datasets" / cache_name
    cache.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        session.headers["User-Agent"] = (
            "Tianyi-Evaluation/1.0 (https://github.com/ACA-Lab/Tianyi)"
        )
        for position, line in enumerate(sources.read_text().splitlines()):
            if positions is not None and position not in positions:
                continue
            row = json.loads(line)
            path = cache / f"{row['rgb_sha256']}.png"
            if path.exists():
                with Image.open(path) as cached:
                    yield position, cached.convert("RGB")
                continue

            url = row.get("crop_url") or row["thumbnail"]
            response = session.get(url, timeout=60)
            response.raise_for_status()
            with Image.open(io.BytesIO(response.content)) as source:
                image = ImageOps.exif_transpose(source) if exif_transpose else source
                image = image.convert("RGB")
            if "thumbnail" in row:
                x, y, w, h = row["crop_xywh"]
                image = image.crop((x, y, x + w, y + h)).resize(
                    (crop_size, crop_size), Image.Resampling.LANCZOS
                )
            if hashlib.sha256(image.tobytes()).hexdigest() != row["rgb_sha256"]:
                raise ValueError(
                    f"Reference crop {position:03d} differs from the scored image: {url}"
                )
            with NamedTemporaryFile(dir=cache, delete=False) as temporary:
                image.save(temporary, format="PNG")
            os.replace(temporary.name, path)
            yield position, image
