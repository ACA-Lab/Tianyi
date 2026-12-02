"""Load the COCO val2014 photos used by the conditioned GenEval runs."""

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

from PIL import Image, ImageOps


def coco_photo(source):
    url = f"https://s3.amazonaws.com/images.cocodataset.org/val2014/COCO_val2014_{source['image_id']:012d}.jpg"
    with urlopen(url) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != source["sha256"]:
        raise ValueError(f"Unexpected content for COCO image {source['image_id']}")
    with Image.open(BytesIO(content)) as image:
        return image.convert("RGB")


def make_reference(sources, load_photo=coco_photo):
    if len(sources) == 1:
        return load_photo(sources[0])

    reference = Image.new("RGB", (512, 512), (127, 127, 127))
    for index, source in enumerate(sources):
        x, y, width, height = source["crop_xywh"]
        crop = load_photo(source).crop((x, y, x + width, y + height))
        thumbnail = ImageOps.contain(crop, (240, 496), method=Image.Resampling.LANCZOS)
        left = 256 * index + (256 - thumbnail.width) // 2
        reference.paste(thumbnail, (left, (512 - thumbnail.height) // 2))
    return reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("requests", type=Path)
    args = parser.parse_args()
    references = [json.loads(line) for line in args.fixture.read_text().splitlines()]
    for index, line in enumerate(args.requests.read_text().splitlines()):
        request = json.loads(line)
        reference = references[index]
        if request["prompt"] != reference["prompt"]:
            raise ValueError(f"COCO reference does not match prompt {index}")
        image = Path(request["image"])
        image.parent.mkdir(parents=True, exist_ok=True)
        make_reference(reference["sources"]).save(image)


if __name__ == "__main__":
    main()
