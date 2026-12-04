"""Project and tone-map the frozen Poly Haven images for DiffusionLight."""

import hashlib
import json
import sys
import tarfile
from pathlib import Path

import requests
from huggingface_hub import hf_hub_download
from PIL import Image

from evaluation.imgedit._benchmark import DATASET, MEMBERS, ROOT, judge_prompt
from evaluation.polyhaven_sun._benchmark import perspective

PROMPT = "a perfect mirrored reflective chrome ball sphere"


def prepare_image(raw):
    crop = perspective(raw, crop_height=192, crop_width=256)
    image = crop.resize((1024, 768), Image.Resampling.LANCZOS)
    square = Image.new("RGB", (1024, 1024))
    square.paste(image, (0, 128))
    return square


def prepare(count, output):
    inputs = output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    archive = hf_hub_download(**DATASET, filename="Benchmark.tar")
    with tarfile.open(archive) as data:
        original = json.load(data.extractfile(f"{MEMBERS}/judge_prompt.json"))["add"]
    schema = json.loads((ROOT / "response_schema.json").read_text())
    (output / "rubrics.json").write_text(
        json.dumps({"add": judge_prompt(original, schema)})
    )

    photos = json.loads(Path(__file__).with_name("photos.json").read_text())[:count]
    with (
        requests.Session() as session,
        (output / "requests.jsonl").open("w") as receipts,
    ):
        for index, photo in enumerate(photos):
            name = photo["id"]
            raw = inputs / f"{name}.hdr"
            if not raw.is_file():
                response = session.get(photo["url"], timeout=90)
                response.raise_for_status()
                raw.write_bytes(response.content)
            if hashlib.sha256(raw.read_bytes()).hexdigest() != photo["hdr_sha256"]:
                raise ValueError(
                    f"Poly Haven HDR differs from the archived input for {name}"
                )
            path = inputs / f"{name}.png"
            prepare_image(raw).save(path)
            if hashlib.sha256(path.read_bytes()).hexdigest() != photo["png_sha256"]:
                raise ValueError(
                    f"Projected image differs from the archived input for {name}"
                )
            receipts.write(
                json.dumps(
                    {
                        "sample_id": f"m506-polyhaven-{index + 1:03d}",
                        "image": str(path),
                        "edit_type": "add",
                        "prompt": PROMPT,
                        "seed": 42 + index,
                        "source_sha256": photo["png_sha256"],
                        "output": str(output / "images" / f"{name}.png"),
                    }
                )
                + "\n"
            )


if __name__ == "__main__":
    prepare(int(sys.argv[1]), Path("/outputs"))
