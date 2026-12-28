"""Download the five frozen Level 1 Dora benchmark meshes."""

import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

from remotezip import RemoteZip
from requests import Session

DATASET = (
    "https://huggingface.co/datasets/aruichen/Dora-bench-256/resolve/"
    "72153f7578d8a0c33d8bf97e65c233e99feab57f/dora-bench-256.zip"
)


class RangeSession(Session):
    def get(self, url, **kwargs):
        # Keep CDN cache keys distinct for the ZIP directory and member ranges.
        return super().get(url, params={"range": kwargs["headers"]["Range"]}, **kwargs)


def prepare(output):
    fixtures = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    with ExitStack() as stack:
        archive = None
        for fixture in fixtures:
            folder = output / f"{fixture['position']:02d}"
            folder.mkdir(parents=True, exist_ok=True)
            mesh = folder / "input.obj"
            if mesh.is_file():
                data = mesh.read_bytes()
            else:
                if archive is None:
                    session = stack.enter_context(RangeSession())
                    archive = stack.enter_context(
                        RemoteZip(DATASET, session=session, timeout=60)
                    )
                data = archive.read(fixture["zip_member"])
            if hashlib.sha256(data).hexdigest() != fixture["sha256"]:
                raise ValueError(f"Mesh content differs for {fixture['zip_member']}")
            if not mesh.is_file():
                mesh.write_bytes(data)
            yield fixture, mesh
