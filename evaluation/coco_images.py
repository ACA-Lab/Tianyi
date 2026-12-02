"""Fetch the original COCO val2014 JPEGs for a frozen image list."""

import hashlib
from urllib.request import urlopen


def coco_sources(output, fixtures):
    sources = output / "sources"
    sources.mkdir(parents=True, exist_ok=True)
    for item in fixtures:
        name = f"COCO_val2014_{item['image_id']:012d}.jpg"
        source = sources / name
        if not source.exists():
            url = f"https://s3.amazonaws.com/images.cocodataset.org/val2014/{name}"
            with urlopen(url) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != item["source_sha256"]:
                raise ValueError(f"COCO source digest differs for {name}")
            source.write_bytes(data)
        yield item, source
