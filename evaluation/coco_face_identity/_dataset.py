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

HERE = Path(__file__).resolve().parent

REFERENCE = "https://raw.githubusercontent.com/TencentARC/PhotoMaker/060b4fcb10b76a4554edf565d6106b7e36c968f0/examples/lenna_woman/lenna.jpg"
INSTANTID_REFERENCE = "https://raw.githubusercontent.com/instantX-research/InstantID/2145b67f9607da6234702063692330185f374486/examples/yann-lecun_resize.jpg"
STORYMAKER_EXAMPLES = "https://raw.githubusercontent.com/RedAIGC/StoryMaker/a7ce766dc30753c126c14247989f8664daca0369/examples"
STORYMAKER_INPUTS = (
    (
        "ldh.png",
        "reference.png",
        "69a8fe59930d0c1d128aa5a807d21645c069d9a5e63735169fc412d6d0394b40",
    ),
    (
        "ldh_mask.png",
        "mask.png",
        "556e6bc69492250108af568cabca433f2d02e4159b544b88799f482c96f39fa9",
    ),
)
CAPTIONS_SHA256 = "7da4cc45cb76ee1642d163e846e1e0a33feffac2e841c9c426d585ea499165a4"
PERSON_TERMS = re.compile(
    r"\b(?:man|men|woman|women|boy|boys|girl|girls|person|people)\b", re.I
)
PROMPT_TEMPLATES = {
    "photomaker": "instagram photo, portrait photo of a {person} img, {caption}, natural skin, high quality",
    "faceid": "photorealistic portrait of a {person}, {caption}, daylight, clear face",
    "kolors_faceid_plus": "instagram photo, portrait photo of a {person}, {caption}, natural skin, high quality",
    "instantid": "A realistic photograph of a {person}. {caption}",
    "storymaker": "A photograph of the same person from the identity reference. {caption}",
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


def storymaker_inputs(output, annotations):
    for filename, local, digest in STORYMAKER_INPUTS:
        with urlopen(f"{STORYMAKER_EXAMPLES}/{filename}", timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"StoryMaker input differs from the archive: {filename}")
        (output / local).write_bytes(data)
    by_id = {row["id"]: row for row in annotations}
    ids = json.loads(HERE.joinpath("storymaker_caption_ids.json").read_text())
    samples = [by_id[index] for index in ids]
    return [{**row, "caption": " ".join(row["caption"].split())} for row in samples]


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
    annotations = json.loads(captions)["annotations"]
    extras = {}
    if args.prompt_style == "storymaker":
        samples = storymaker_inputs(output, annotations)
        extras["mask"] = str(output / "mask.png")
    else:
        is_instantid = args.prompt_style == "instantid"
        with urlopen(
            INSTANTID_REFERENCE if is_instantid else REFERENCE, timeout=60
        ) as response:
            with Image.open(BytesIO(response.read())) as source:
                image = source.convert("RGB")
        if is_instantid:
            image = image.resize((768, 768))
        image.save(reference)
        samples = select_captions(annotations)
    with (output / "requests.jsonl").open("w") as manifest:
        for index, row in enumerate(samples):
            request = {
                "image": str(reference),
                "prompt": caption_prompt(row["caption"].strip(), args.prompt_style),
                "seed": 42 + index,
                "output": str(output / "images" / f"{index:03d}.png"),
                **extras,
            }
            manifest.write(json.dumps(request) + "\n")


if __name__ == "__main__":
    main()
