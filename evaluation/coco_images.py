"""Fetch the original COCO validation JPEGs for a frozen image list."""

import hashlib
from urllib.request import urlopen


def coco_sources(output, fixtures, split="val2014"):
    sources = output / "sources"
    sources.mkdir(parents=True, exist_ok=True)
    for item in fixtures:
        prefix = "COCO_val2014_" if split == "val2014" else ""
        name = f"{prefix}{item['image_id']:012d}.jpg"
        source = sources / name
        if not source.exists():
            url = f"https://s3.amazonaws.com/images.cocodataset.org/{split}/{name}"
            with urlopen(url) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != item["source_sha256"]:
                raise ValueError(f"COCO source digest differs for {name}")
            source.write_bytes(data)
        yield item, source
