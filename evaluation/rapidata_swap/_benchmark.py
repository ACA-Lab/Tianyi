"""Read the frozen face crops, scene images and credits from the Rapidata photo shards."""

import hashlib
import io
import json
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, hf_hub_download
from PIL import Image

from evaluation.imgedit._benchmark import DATASET, MEMBERS, ROOT, judge_prompt

PHOTOS = "datasets/Rapidata/multi-step-image-edit-identity-drift-human-feedback-benchmark@8544081da40cb3715c337a1f412c6c0f7119f90a/photos"
INSTRUCTION = "jhuangswap, replace the face and identity of the person in image 2 with the person in image 1; preserve the hair, clothing, pose, lighting and background of image 2. Photorealistic portrait."
CREDITS = ["title", "author", "credit_line", "source_page", "licence", "licence_url"]


def image_data(row, asset, field):
    data = row[field]["bytes"]
    if asset.get("jpeg"):
        buffer = io.BytesIO()
        with Image.open(io.BytesIO(data)) as image:
            image.convert("RGB").save(buffer, "JPEG", quality=75, subsampling=2)
        data = buffer.getvalue()
    if hashlib.sha256(data).hexdigest() != asset["sha256"]:
        raise ValueError(f"Reference image differs for {row['photo_id']}")
    return data


def fetch_photo_assets(assets, inputs):
    groups = defaultdict(lambda: defaultdict(dict))
    for asset, field in assets:
        groups[asset["shard"]][asset["group"]][asset["photo_id"]] = (asset, field)
    files, credits = {}, {}
    fs = HfFileSystem()
    for shard, selections in groups.items():
        with fs.open(
            f"{PHOTOS}/train-{shard:05d}.parquet",
            "rb",
            block_size=1024 * 1024,
            cache_type="none",
        ) as source:
            table = pq.ParquetFile(source)
            for group, photos in selections.items():
                fields = sorted({field for _, field in photos.values()})
                rows = table.read_row_group(
                    group, columns=["photo_id", *fields, *CREDITS]
                ).to_pylist()
                for row in rows:
                    photo = row["photo_id"]
                    if photo in photos:
                        asset, field = photos[photo]
                        path = inputs / (
                            photo + (".jpg" if asset.get("jpeg") else ".png")
                        )
                        path.write_bytes(image_data(row, asset, field))
                        files[photo] = str(path)
                        credits[photo] = {key: row[key] for key in CREDITS}
    return files, credits


def fetch_photos(pairs, inputs):
    assets = (
        (asset, field)
        for pair in pairs
        for asset, field in zip(pair, ("reference_face", "resized_image"), strict=True)
    )
    return fetch_photo_assets(assets, inputs)


def swap_rubric(original, schema):
    rubric = judge_prompt(original, schema)
    rubric["text"] = rubric["text"].replace(
        "two images (before and after editing) and the corresponding editing instructions.",
        "named reference inputs in this order: 1. source_face: The identity source face in the first reference.; 2. condition_image: The one-person target scene in the second reference, to preserve except for identity.. The final image is the generated edited result. Evaluate the generated result against the first identity-source face and the second target scene for the instructed face and identity replacement.",
    )
    return rubric


def prepare(count, output):
    inputs = output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    pairs = json.loads(Path(__file__).with_name("pairs.json").read_text())[:count]
    files, credits = fetch_photos(pairs, inputs)
    (output / "attribution.json").write_text(
        json.dumps(credits, ensure_ascii=False, indent=2)
    )
    with (output / "requests.jsonl").open("w") as requests:
        for index, (face, scene) in enumerate(pairs, 1):
            sid = f"m1338-photo-{index:03d}"
            req = {
                "sample_id": sid,
                "edit_type": "replace",
                "prompt": INSTRUCTION,
                "image": [files[face["photo_id"]], files[scene["photo_id"]]],
                "source_sha256": {
                    "source_face": face["sha256"],
                    "condition_image": scene["sha256"],
                },
                "seed": index + 41,
                "output": str(output / "images" / f"{sid}.png"),
            }
            requests.write(json.dumps(req) + "\n")
    archive = hf_hub_download(**DATASET, filename="Benchmark.tar")
    with tarfile.open(archive) as data:
        original = json.load(data.extractfile(f"{MEMBERS}/judge_prompt.json"))[
            "replace"
        ]
    schema = json.loads((ROOT / "response_schema.json").read_text())
    (output / "rubrics.json").write_text(
        json.dumps({"replace": swap_rubric(original, schema)})
    )


if __name__ == "__main__":
    prepare(int(sys.argv[1]), Path("/outputs"))
