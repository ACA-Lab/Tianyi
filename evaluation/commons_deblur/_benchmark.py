"""Apply the author's no-crop geometry and Gaussian blur to the frozen Commons thumbnails."""

import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import requests
from huggingface_hub import hf_hub_download
from Inference_deblurNet import resize_and_pad_image
from PIL import Image, ImageFilter

from evaluation.imgedit._benchmark import DATASET, MEMBERS, ROOT, judge_prompt


def prepare(count, output):
    inputs = output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    archive = hf_hub_download(**DATASET, filename="Benchmark.tar")
    with tarfile.open(archive) as data:
        original = json.load(data.extractfile(f"{MEMBERS}/judge_prompt.json"))["adjust"]
    rubric = judge_prompt(
        original, json.loads((ROOT / "response_schema.json").read_text())
    )
    (output / "rubrics.json").write_text(json.dumps({"adjust": rubric}))
    photos = json.loads(Path(__file__).with_name("photos.json").read_text())[:count]
    with (
        requests.Session() as session,
        (output / "requests.jsonl").open("w") as requests_file,
    ):
        session.headers["User-Agent"] = (
            "Tianyi-Reproducibility/1.0 (https://github.com/ACA-Lab/Tianyi)"
        )
        session.headers["Accept"] = "image/jpeg"
        for index, photo in enumerate(photos, 1):
            response = session.get(photo["url"], timeout=60)
            response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest() not in (
                photo["sha256"],
                photo.get("alternate_sha256"),
            ):
                raise ValueError(
                    f"Frozen Commons thumbnail differs for {photo['title']}"
                )
            sid = f"genfocus-{index:03d}"
            clean, blurred = (
                inputs / f"{sid}-reference.png",
                inputs / f"{sid}-condition.png",
            )
            with Image.open(io.BytesIO(response.content)) as source:
                image = resize_and_pad_image(source.convert("RGB"), 0)
                image.save(clean)
                image.filter(ImageFilter.GaussianBlur(8.0)).save(blurred)
            req = {
                "sample_id": sid,
                "seed": 41 + index,
                "edit_type": "adjust",
                "prompt": "a sharp photo with everything in focus",
                "image": str(blurred),
                "judge_references": [str(clean)],
                "source_sha256": {
                    "condition_image": hashlib.sha256(blurred.read_bytes()).hexdigest(),
                    "reference_image": hashlib.sha256(clean.read_bytes()).hexdigest(),
                },
                "output": str(output / "images" / f"{sid}.png"),
            }
            requests_file.write(json.dumps(req) + "\n")


if __name__ == "__main__":
    prepare(int(sys.argv[1]), Path("/outputs"))
