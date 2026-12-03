"""Prepare the Wikimedia Commons reference crops for the two aurora models."""

import csv
import hashlib
import io
from pathlib import Path

import requests
from PIL import Image, ImageOps


def aurora_photos(directory, size):
    source = Path(__file__).with_name("aurora_photos.csv")
    with source.open(newline="") as file, requests.Session() as session:
        rows = list(csv.DictReader(file))
        session.headers["User-Agent"] = (
            "Tianyi-Evaluation/1.0 (https://github.com/ACA-Lab/Tianyi)"
        )
        for row in rows:
            response = session.get(row["thumbnail"], timeout=60)
            response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest() != row["sha256"]:
                raise ValueError(f"Commons thumbnail changed for {row['id']}")
            with Image.open(io.BytesIO(response.content)) as image:
                rgb = ImageOps.exif_transpose(image).convert("RGB")
                crop = ImageOps.fit(rgb, (size, size), method=Image.Resampling.BICUBIC)
                crop.save(directory / (row["id"] + ".png"))
    return len(rows)
