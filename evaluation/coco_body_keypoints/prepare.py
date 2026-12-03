"""Fetch the COCO val2017 images and retain their full keypoint annotations."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import torch
from torch.hub import download_url_to_file

from evaluation.coco_images import coco_sources

FIXTURE = Path(__file__).with_name("fixtures.json")
ANNOTATIONS_URL = "https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip"
ANNOTATIONS_SHA256 = "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268"


def prepare(output, fixture, annotations_only=False):
    path = Path(torch.hub.get_dir()) / "datasets" / "annotations_trainval2017.zip"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        download_url_to_file(ANNOTATIONS_URL, str(path), hash_prefix=ANNOTATIONS_SHA256)
    with ZipFile(path) as archive:
        with archive.open("annotations/person_keypoints_val2017.json") as source:
            data = json.load(source)
    ids = {row["image_id"] for row in fixture}
    data["images"] = sorted(
        (image for image in data["images"] if image["id"] in ids),
        key=lambda image: image["id"],
    )
    data["annotations"] = [ann for ann in data["annotations"] if ann["image_id"] in ids]
    (output / "annotations.json").write_text(
        json.dumps(data, separators=(",", ":")) + "\n"
    )

    if not annotations_only:
        requests = [
            {"image_id": row["image_id"], "path": str(path)}
            for row, path in coco_sources(output, fixture, split="val2017")
        ]
        (output / "requests.json").write_text(json.dumps(requests, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations-only", action="store_true")
    args = parser.parse_args()
    prepare(Path("/outputs"), json.loads(FIXTURE.read_text()), args.annotations_only)
