"""Extract the fixed 100 T1 volumes from the official IXI distribution."""

import csv
import hashlib
import shutil
import tarfile
from pathlib import Path

import torch

URL = "https://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-T1.tar"
SHA256 = "56bbe911fbe967f7d1b830a552995263bdba281e0a6eb78e62f1c38d88a946a9"


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_reference(directory):
    with Path(__file__).with_name("references.csv").open(newline="") as file:
        expected = {row["filename"]: row["sha256"] for row in csv.DictReader(file)}
    directory.mkdir(parents=True, exist_ok=True)
    pending = {
        name
        for name, digest in expected.items()
        if not (directory / name).is_file() or file_sha256(directory / name) != digest
    }
    if pending:
        archive_path = Path(torch.hub.get_dir()) / "IXI-T1.tar"
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        if not archive_path.exists():
            torch.hub.download_url_to_file(URL, str(archive_path), hash_prefix=SHA256)
        with tarfile.open(archive_path) as archive:
            for member in archive:
                name = Path(member.name).name
                if member.isfile() and name in pending:
                    target = directory / name
                    with (
                        archive.extractfile(member) as stream,
                        target.open("wb") as file,
                    ):
                        shutil.copyfileobj(stream, file)
                    if file_sha256(target) != expected[name]:
                        raise ValueError(f"IXI reference checksum mismatch: {name}")
                    pending.remove(name)
                    if not pending:
                        break
    if pending:
        raise ValueError(f"Missing IXI references: {sorted(pending)}")
    return list(expected)
