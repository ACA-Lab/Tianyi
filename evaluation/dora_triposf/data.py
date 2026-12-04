"""Download the five frozen Level 1 Dora benchmark meshes."""

import hashlib
import json
from pathlib import Path

from remotezip import RemoteZip

DATASET = (
    "https://huggingface.co/datasets/aruichen/Dora-bench-256/resolve/"
    "72153f7578d8a0c33d8bf97e65c233e99feab57f/dora-bench-256.zip"
)


def prepare(output):
    fixtures = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    with RemoteZip(DATASET, timeout=60) as archive:
        for fixture in fixtures:
            folder = output / f"{fixture['position']:02d}"
            folder.mkdir(parents=True, exist_ok=True)
            mesh = folder / "input.obj"
            data = archive.read(fixture["zip_member"])
            if hashlib.sha256(data).hexdigest() != fixture["sha256"]:
                raise ValueError(f"Mesh content differs for {fixture['zip_member']}")
            mesh.write_bytes(data)
            yield fixture, mesh
