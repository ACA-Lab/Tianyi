"""Fetch the frozen iNaturalist photographs with their original evaluation filenames."""

import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch


def cat_photos(directory):
    cache = Path(torch.hub.get_dir()) / "datasets" / "inaturalist_cats"
    cache.mkdir(exist_ok=True, parents=True)
    with Path(__file__).with_name("inaturalist_cats.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))

    def fetch(row):
        photo = cache / f"{row['sha256']}.jpg"
        if not photo.is_file():
            torch.hub.download_url_to_file(
                row["photo_url"], str(photo), hash_prefix=row["sha256"], progress=False
            )
        (directory / row["filename"]).symlink_to(photo)

    with ThreadPoolExecutor(max_workers=6) as workers:
        list(workers.map(fetch, rows))
    return len(rows)
