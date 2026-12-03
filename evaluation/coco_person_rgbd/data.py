"""Select the scored COCO 2014 validation captions from the official annotations."""

import json
from pathlib import Path
from zipfile import ZipFile

import torch

URL = "https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2014.zip"
SHA256 = "031296bbc80c45a1d1f76bf9a90ead27e94e99ec629208449507a4917a3bf009"


def captions():
    path = Path(torch.hub.get_dir()) / "datasets" / "annotations_trainval2014.zip"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(URL, str(path), hash_prefix=SHA256)
    with ZipFile(path) as archive:
        with archive.open("annotations/person_keypoints_val2014.json") as stream:
            people = {
                row["image_id"]
                for row in json.load(stream)["annotations"]
                if row["num_keypoints"] >= 5
            }
        with archive.open("annotations/captions_val2014.json") as stream:
            annotations = json.load(stream)["annotations"]
    first = {}
    for row in sorted(annotations, key=lambda item: item["id"]):
        first.setdefault(row["image_id"], row)
    image_ids = sorted(people & first.keys())
    return [first[image_ids[i * (len(image_ids) - 1) // 99]] for i in range(100)]
