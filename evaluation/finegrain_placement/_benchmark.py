"""Rebuild the frozen Dollar Street scenes, ABO cutouts and Judge box guides."""

import hashlib
import io
import json
import sys
import tarfile
from itertools import product
from pathlib import Path

import numpy as np
import requests
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw

from evaluation.imgedit._benchmark import DATASET, MEMBERS, ROOT, judge_prompt

SOURCE = Path(__file__).with_name("sources.json")
ROW_API = "https://datasets-server.huggingface.co/rows"
ROLE_ORDER = (
    "1. scene_image: Unmarked original real scene and model scene input.; "
    "2. reference_image: RGBA product cutout and model reference input.; "
    "3. placement_guide: The original scene with a red rectangle showing the frozen "
    "intended placement; supplied only to Judge, not to the model."
)


def checked_write(path, data, expected):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Frozen asset differs for {path.name}")
    path.write_bytes(data)


def get(session, url, **kwargs):
    response = session.get(url, timeout=45, **kwargs)
    response.raise_for_status()
    return response


def prepare_scenes(session, rows, inputs):
    for row in rows:
        name = row["id"]
        data = get(session, row["original_url"]).content
        checked_write(inputs / f"{name}.jpg", data, row["sha256"])
        with Image.open(io.BytesIO(data)) as source:
            image = source.convert("RGB")
        ImageDraw.Draw(image).rectangle(
            row["bbox_xyxy"],
            outline=(255, 0, 0),
            width=max(2, round(min(image.size) / 250)),
        )
        png = io.BytesIO()
        image.save(png, "PNG")
        checked_write(inputs / f"{name}-guide.png", png.getvalue(), row["guide_sha256"])


def prepare_products(session, dataset, rows, inputs):
    for row in rows:
        response = get(
            session,
            ROW_API,
            params={
                "dataset": dataset["dataset"],
                "config": "images_original",
                "split": "train",
                "offset": row["row_index"],
                "length": 1,
            },
        ).json()
        image = response["rows"][0]["row"]["image"]
        data = get(session, image["src"]).content
        name = row["image_id"]
        checked_write(inputs / f"{name}.jpg", data, row["sha256"])
        with Image.open(io.BytesIO(data)) as source:
            rgb = np.asarray(source.convert("RGB"))
        alpha = np.where(np.min(rgb, axis=2) > 243, 0, 255).astype(np.uint8)
        png = io.BytesIO()
        Image.fromarray(np.dstack((rgb, alpha))).save(png, "PNG")
        checked_write(
            inputs / f"{name}.png", png.getvalue(), row["derived_rgba_sha256"]
        )


def placement_rubric(original, schema):
    rubric = judge_prompt(original, schema)
    rubric["text"] = rubric["text"].replace(
        "You will be given two images (before and after editing) and the corresponding editing instructions.",
        f"You will be given named reference inputs in this order: {ROLE_ORDER}. "
        "The final image is the generated edited result. Assess the final image as "
        "product placement: the third reference is the original scene with a red rectangle "
        "marking the requested placement, supplied only to the Judge. The first is the "
        "unmarked model-input scene; the second is the product cutout. The output should "
        "place the referenced product inside that rectangle while preserving the scene.",
        1,
    )
    return rubric


def prepare(count, output):
    sources = json.loads(SOURCE.read_text())
    scenes, products = sources["scenes"], sources["products"]
    inputs = output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        prepare_scenes(session, scenes, inputs)
        prepare_products(session, sources["product_dataset"], products, inputs)
    pairs = list(product(scenes, products))[:count]
    with (output / "requests.jsonl").open("w") as stream:
        for index, (scene, item) in enumerate(pairs, 1):
            sample_id = f"m661-product-placement-{index:03d}"
            request = {
                "sample_id": sample_id,
                "edit_type": "replace",
                "prompt": "Add this in the box",
                "image": [
                    str(inputs / f"{scene['id']}.jpg"),
                    str(inputs / f"{item['image_id']}.png"),
                ],
                "source_sha256": {
                    "scene_image": scene["sha256"],
                    "reference_image": item["derived_rgba_sha256"],
                },
                "judge_references": [str(inputs / f"{scene['id']}-guide.png")],
                "bbox_xyxy": scene["bbox_xyxy"],
                "seed": index + 41,
                "output": str(output / "images" / f"{sample_id}.png"),
            }
            stream.write(json.dumps(request) + "\n")
    archive = hf_hub_download(**DATASET, filename="Benchmark.tar")
    with tarfile.open(archive) as data:
        original = json.load(data.extractfile(f"{MEMBERS}/judge_prompt.json"))[
            "replace"
        ]
    schema = json.loads((ROOT / "response_schema.json").read_text())
    rubric = placement_rubric(original, schema)
    (output / "rubrics.json").write_text(json.dumps({"replace": rubric}))
    (output / "attribution.json").write_text(SOURCE.read_text())


if __name__ == "__main__":
    prepare(int(sys.argv[1]), Path("/outputs"))
