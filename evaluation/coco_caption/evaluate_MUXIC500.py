"""Evaluate SD3.5 Large on captions from COCO val2014."""

import json

from evaluation._clipscore_MUXIC500 import benchmark
from evaluation.coco_images import annotation_archive


def prompts():
    with annotation_archive() as archive:
        captions = json.loads(archive.read("annotations/captions_val2014.json"))
    by_image = {}
    for caption in captions["annotations"]:
        by_image.setdefault(caption["image_id"], caption["caption"])
    return [by_image[image_id] for image_id in sorted(by_image)[:5000]]


if __name__ == "__main__":
    benchmark(
        "evaluation.coco_caption.evaluate_MUXIC500", "coco_caption", prompts, 2227
    )
