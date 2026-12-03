"""Read the 100 frozen image members from the public ImageNetV2 release."""

import json
from pathlib import Path

from evaluation.tar_images import fetch_images

ARCHIVE = "https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/d626240be2538720e83103a0e1178d24aca8b12c/imagenetv2-matched-frequency.tar.gz"


def prepare(output):
    fixture = Path(__file__).with_name("images.jsonl")
    records = [json.loads(line) for line in fixture.read_text().splitlines()]
    images = fetch_images(ARCHIVE, records, output / "inputs")
    requests = [
        {
            "image": str(path),
            "seed": 42 + index,
            "output": str(output / "generated" / f"{index:03d}.png"),
        }
        for index, path in enumerate(images)
    ]
    (output / "requests.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in requests)
    )


if __name__ == "__main__":
    prepare(Path("/outputs"))
