"""Download the credited iNaturalist photos in fixture order."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


def load_photos(fixture, directory):
    rows = [json.loads(line) for line in Path(fixture).read_text().splitlines()]
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for row in rows:
        path = directory / f"{row['photo_id']}.jpg"
        if not path.exists():
            with urlopen(row["photo_url_medium"]) as response:
                data = response.read()
        else:
            data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(
                f"iNaturalist photo {row['photo_id']} differs from the scored image"
            )
        if not path.exists():
            path.write_bytes(data)
        paths.append(path)
    return rows, paths
