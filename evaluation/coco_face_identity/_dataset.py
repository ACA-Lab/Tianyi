"""Prepare the 100 COCO person-caption requests for face identity evaluation."""

import argparse
import hashlib
import json
import random
import re
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

from PIL import Image

from evaluation.coco_images import annotation_archive

REFERENCE = "https://raw.githubusercontent.com/TencentARC/PhotoMaker/060b4fcb10b76a4554edf565d6106b7e36c968f0/examples/lenna_woman/lenna.jpg"
CAPTIONS_SHA256 = "ee4c7a657443714cc448e12e6193c4d4616de8ad2382a07b8f702ee5e3c46d2b"
PERSON_TERMS = re.compile(
    r"\b(?:man|men|woman|women|boy|boys|girl|girls|person|people)\b", re.I
)
PROMPT_TEMPLATES = {
    "photomaker": "instagram photo, portrait photo of a {person} img, {caption}, natural skin, high quality",
    "faceid": "photorealistic portrait of a {person}, {caption}, daylight, clear face",
    "kolors_faceid_plus": "instagram photo, portrait photo of a {person}, {caption}, natural skin, high quality",
}


def select_captions(annotations):
    first_by_image = {}
    for row in sorted(annotations, key=lambda item: item["id"]):
        if PERSON_TERMS.search(row["caption"]):
            first_by_image.setdefault(row["image_id"], row)
    candidates = sorted(first_by_image.values(), key=lambda row: row["image_id"])
    return sorted(
        random.Random(2042).sample(candidates, 100), key=lambda row: row["image_id"]
    )


def caption_prompt(caption, style="photomaker"):
    if re.search(r"\b(?:woman|women|girl|girls)\b", caption, re.I):
        person = "woman"
    elif re.search(r"\b(?:man|men|boy|boys)\b", caption, re.I):
        person = "man"
    else:
        person = "person"
    return PROMPT_TEMPLATES[style].format(person=person, caption=caption)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prompt-style", choices=PROMPT_TEMPLATES, default="photomaker"
    )
    args = parser.parse_args()
    output = Path("/outputs")
    with annotation_archive() as archive:
        captions = archive.read("annotations/captions_val2014.json")
    if hashlib.sha256(captions).hexdigest() != CAPTIONS_SHA256:
        raise ValueError("COCO val2014 captions differ from the frozen dataset")
    reference = output / "reference.png"
    with urlopen(REFERENCE, timeout=60) as response:
        with Image.open(BytesIO(response.read())) as source:
            source.convert("RGB").save(reference)
    samples = select_captions(json.loads(captions)["annotations"])
    with (output / "requests.jsonl").open("w") as manifest:
        for index, row in enumerate(samples):
            request = {
                "image": str(reference),
                "prompt": caption_prompt(row["caption"].strip(), args.prompt_style),
                "seed": 42 + index,
                "output": str(output / "images" / f"{index:03d}.png"),
            }
            manifest.write(json.dumps(request) + "\n")


if __name__ == "__main__":
    main()
