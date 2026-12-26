"""Prepare the archived paired HDTF test clip from the public dataset."""

import csv
import json
import subprocess
from pathlib import Path

import requests
from huggingface_hub import hf_hub_download

from evaluation.zip_members import download_member, file_hash

OUTPUT = Path("/outputs")
FFMPEG = "/opt/tianyi/ffmpeg44/bin/ffmpeg"


def main():
    fixture = json.loads(Path(__file__).with_name("fixture.json").read_text())
    source = {
        "repo_id": fixture["repo_id"],
        "revision": fixture["revision"],
        "repo_type": "dataset",
    }
    url = f"https://huggingface.co/datasets/{source['repo_id']}/resolve/{source['revision']}/clips.zip"
    spec = fixture["zip_range"]
    with requests.Session() as session:
        clip = download_member(
            session,
            f"{url}?download=true&part={spec['offset']}",
            fixture["clip"],
            spec,
            OUTPUT,
        )
    with open(hf_hub_download(**source, filename="metadata.csv"), newline="") as stream:
        (prompt,) = [
            row["text"]
            for row in csv.DictReader(stream)
            if row["file_name"] == fixture["clip"]
        ]
    (OUTPUT / "prompt.txt").write_text(prompt)
    for name, digest, options in (
        ("reference.png", fixture["reference_sha256"], ["-frames:v", "1"]),
        (
            "condition.wav",
            fixture["audio_sha256"],
            ["-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le"],
        ),
    ):
        path = OUTPUT / name
        subprocess.run(
            [FFMPEG, "-nostdin", "-v", "error", "-y", "-i", clip, *options, path],
            check=True,
        )
        if file_hash(path) != digest:
            raise ValueError(f"Unexpected HDTF extraction for {name}")


if __name__ == "__main__":
    main()
