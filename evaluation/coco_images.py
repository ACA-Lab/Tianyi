"""Fetch the original COCO validation JPEGs for a frozen image list."""

import hashlib
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

URL = "https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2014.zip"
SHA256 = "031296bbc80c45a1d1f76bf9a90ead27e94e99ec629208449507a4917a3bf009"


def annotation_archive():
    import torch

    path = Path(torch.hub.get_dir()) / "datasets" / "annotations_trainval2014.zip"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(URL, str(path), hash_prefix=SHA256)
    return ZipFile(path)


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
