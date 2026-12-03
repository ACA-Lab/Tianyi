"""Select the scored COCO 2014 validation captions from the official annotations."""

import json
from collections import defaultdict

from evaluation.coco_images import annotation_archive


def captions(*, include_keypoints=False):
    with annotation_archive() as archive:
        with archive.open("annotations/person_keypoints_val2014.json") as stream:
            people = defaultdict(list)
            for row in json.load(stream)["annotations"]:
                if row["num_keypoints"] >= 5:
                    people[row["image_id"]].append(row)
        with archive.open("annotations/captions_val2014.json") as stream:
            annotations = json.load(stream)["annotations"]
    first = {}
    for row in sorted(annotations, key=lambda item: item["id"]):
        first.setdefault(row["image_id"], row)
    image_ids = sorted(people.keys() & first.keys())
    selected = [first[image_ids[i * (len(image_ids) - 1) // 99]] for i in range(100)]
    if include_keypoints:
        for row in selected:
            ordered = sorted(
                people[row["image_id"]],
                key=lambda p: (-p["num_keypoints"], -p["area"], p["id"]),
            )
            row["keypoints"] = [person["keypoints"] for person in ordered]
    return selected
