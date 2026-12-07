"""Read RGB and Kinect depth pairs from Microsoft's Chess sequences."""

import json
import zipfile
from pathlib import Path

import requests

from evaluation.zip_members import download_member

URL = "https://download.microsoft.com/download/2/8/5/28564B23-0828-408F-8631-23B1EFF1DAC8/chess.zip"


def frames(ids, output, sequence_name="seq-03"):
    spec = json.loads(Path(__file__).with_name("sequence.json").read_text())[
        sequence_name
    ]
    with requests.Session() as session:
        archive = download_member(
            session,
            URL + f"?member={sequence_name}",
            f"{sequence_name}.zip",
            spec,
            output,
            range_size=16 * 1024 * 1024,
        )
    pairs = []
    with zipfile.ZipFile(archive) as sequence:
        for frame in ids:
            stem = f"{sequence_name}/frame-{frame:06d}"
            rgb = Path(sequence.extract(stem + ".color.png", output))
            depth = Path(sequence.extract(stem + ".depth.png", output))
            pairs.append((rgb, depth))
    return pairs
