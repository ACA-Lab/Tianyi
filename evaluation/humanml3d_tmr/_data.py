"""Prepare the fixed 15 HumanML3D prompts and reference motions."""

import json
from pathlib import Path
from zipfile import ZipFile

import requests
from huggingface_hub import hf_hub_download, hf_hub_url

from evaluation.zip_members import download_member

FIXTURES = Path(__file__).with_name("fixtures.json")


def prepare(output):
    config = json.loads(FIXTURES.read_text())
    repo = {
        "repo_id": config["repo_id"],
        "revision": config["revision"],
        "repo_type": "dataset",
    }
    motion_zip = hf_hub_url(**repo, filename="motion_data.zip")
    captions = hf_hub_download(**repo, filename="texts.zip")
    with (
        requests.Session() as session,
        ZipFile(captions) as texts,
        (output / "requests.jsonl").open("w") as stream,
    ):
        filenames = {
            Path(name).stem: name for name in texts.namelist() if name.endswith(".txt")
        }
        for position, spec in enumerate(config["motions"]):
            identity = spec["id"]
            text = texts.read(filenames[identity]).decode().splitlines()[0]
            caption = text.split("#", 1)[0].strip()
            filename = f"{identity}.npy"
            ground_truth = download_member(
                session, motion_zip, filename, spec, output / "reference"
            )
            request = {
                "id": identity,
                "caption": caption,
                "seed": 42 + position,
                "reference": str(ground_truth),
                "output": str(output / "generated" / filename),
            }
            stream.write(json.dumps(request) + "\n")


if __name__ == "__main__":
    prepare(Path("/outputs"))
