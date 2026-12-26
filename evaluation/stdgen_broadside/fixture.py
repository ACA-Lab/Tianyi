"""Fetch the eight frozen CC0 Broadside characters and prepare their front views."""

import hashlib
import io
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile

import requests

MANIFEST = Path(__file__).with_name("fixtures.json")
BLENDER = "/opt/tianyi/blender/blender"


def prepare(output, row):
    directory = output / row["name"]
    directory.mkdir(parents=True, exist_ok=True)
    avatar = directory / "avatar.vrm"
    with requests.Session() as session:
        session.trust_env = False
        response = session.get(row["url"], timeout=90)
        response.raise_for_status()
    with ZipFile(io.BytesIO(response.content)) as archive:
        data = archive.read(row["member"])
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"Broadside asset changed: {row['name']}")
    avatar.write_bytes(data)
    subprocess.run(
        [
            "xvfb-run",
            "-a",
            BLENDER,
            "-b",
            "--python-exit-code",
            "1",
            "--python",
            Path(__file__).with_name("render.py"),
            "--",
            avatar,
            directory,
        ],
        check=True,
    )


if __name__ == "__main__":
    for sample in json.loads(MANIFEST.read_text()):
        prepare(Path("/outputs/fixtures"), sample)
