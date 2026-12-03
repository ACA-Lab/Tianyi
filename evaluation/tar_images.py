"""Read the selected image members from a public benchmark archive."""

import hashlib
import tarfile
from urllib.request import urlopen


def fetch_images(url, rows, directory):
    needed = {row["path"]: row["sha256"] for row in rows}
    for name, digest in needed.copy().items():
        path = directory / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            del needed[name]
    if needed:
        with (
            urlopen(url) as response,
            tarfile.open(fileobj=response, mode="r|*") as archive,
        ):
            for member in archive:
                if member.name in needed:
                    data = archive.extractfile(member).read()
                    if hashlib.sha256(data).hexdigest() != needed.pop(member.name):
                        raise ValueError(
                            f"Dataset image differs from the frozen split: {member.name}"
                        )
                    path = directory / member.name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
                    if not needed:
                        break
        if needed:
            raise FileNotFoundError(
                f"{len(needed)} selected images are missing from the archive"
            )
    return [directory / row["path"] for row in rows]
