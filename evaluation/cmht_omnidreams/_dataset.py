"""Download the selected CMHT frames and render the model's box conditions."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from evaluation.cmht_omnidreams._render import render
from evaluation.zip_members import download_member

ROOT = Path(__file__).parent
URL = "https://macdrive.mcmaster.ca/d/2d54f23bc41f48bd9a2d/files/?p=%2Fdrive_dusk_clear_0.zip&dl=1"
PROMPT = (
    "Driving scene from a front-facing car camera. Urban environment with roads, vehicles, "
    "pedestrians, traffic signs, and buildings. Clear visibility, realistic lighting, "
    "photorealistic quality. High resolution dashcam footage of city driving."
)


def download_source(destination):
    members = json.loads((ROOT / "members.json").read_text())
    with requests.Session() as session:
        # Resolve the share to its current file endpoint before issuing member ranges.
        with session.get(
            URL, headers={"Range": "bytes=0-0"}, stream=True, timeout=30
        ) as source:
            source.raise_for_status()
            endpoint = source.url

        def fetch(member):
            spec = members[member]
            start = spec["offset"]
            end = start + spec["length"] - 1
            return download_member(
                session, f"{endpoint}?range={start}-{end}", member, spec, destination
            )

        with ThreadPoolExecutor(max_workers=4) as pool:
            for _ in pool.map(fetch, members):
                pass
    return destination / "drive_dusk_1"


def main():
    output = Path("/outputs")
    source = download_source(output / "source")
    starts = json.loads((ROOT / "starts.json").read_text())
    with (output / "requests.jsonl").open("w") as requests_file:
        for index, start in enumerate(starts):
            fixture = output / "inputs" / f"{index:02d}"
            render(source, start, fixture)
            request = {
                "image": str(fixture / "initial_rgb.png"),
                "condition": str(fixture / "condition"),
                "prompt": PROMPT,
                "seed": 42 + index,
                "output": str(output / "videos" / f"{index:02d}.mp4"),
            }
            requests_file.write(json.dumps(request) + "\n")


if __name__ == "__main__":
    main()
