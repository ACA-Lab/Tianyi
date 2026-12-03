"""Read the selected AniGAN testA images from the authors' ZIP."""

import hashlib
import json
import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryFile

import requests

from evaluation.zip_members import download_member

DATASET_URL = (
    "https://drive.usercontent.google.com/download"
    "?id=1Exc6QumR2r0aFUtfHOdAgle4F4I9zwF3&export=download&confirm=t"
)


def fetch_references(folder):
    manifest = json.loads(Path(__file__).with_name("references.json").read_text())

    def fetch(item):
        name, member = item
        with requests.Session() as session:
            return download_member(
                session,
                f"{DATASET_URL}&offset={member['offset']}",
                name,
                member,
                folder,
            )

    with ThreadPoolExecutor(max_workers=8) as executor:
        return list(executor.map(fetch, manifest.items()))


def copy_range(session, target, start, stop):
    range_header = {"Range": f"bytes={start}-{stop - 1}"}
    with session.get(
        f"{DATASET_URL}&offset={start}&length={stop - start}",
        headers=range_header,
        stream=True,
        timeout=90,
    ) as response:
        response.raise_for_status()
        received = response.headers.get("Content-Range", "").split("/")[0]
        if response.status_code != 206 or received != f"bytes {start}-{stop - 1}":
            raise OSError("AniGAN ZIP server did not return the requested range")
        target.seek(start)
        shutil.copyfileobj(response.raw, target)
        if target.tell() != stop:
            raise OSError("Incomplete AniGAN ZIP range")


def fetch_full_test_a(directory):
    hashes = json.loads(
        Path(__file__).with_name("testa_complete.sha256.json").read_text()
    )
    directory.mkdir(parents=True, exist_ok=True)
    archive_size = 1_246_684_063
    with TemporaryFile() as archive, requests.Session() as session:
        # The testA files precede the other splits. The ZIP directory is at the end.
        archive.truncate(archive_size)
        copy_range(session, archive, 0, 114_000_000)
        copy_range(session, archive, archive_size - 4 * 1024**2, archive_size)
        with zipfile.ZipFile(archive) as source:
            for filename, expected in hashes.items():
                data = source.read(f"face2anime/test/testA/{filename}")
                if hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError(f"AniGAN testA file changed: {filename}")
                (directory / filename).write_bytes(data)
    return [directory / name for name in hashes]
