"""Recreate the dataset viewer's JPEG references from the pinned test shard."""

import hashlib
import io
import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image


def load_references(config):
    shard = hf_hub_download(**config["dataset"])
    start = config["first_row"] - config["shard_start"]
    rows = pq.read_table(shard, columns=["label", "image"]).slice(
        start, config["count"]
    )
    references = []
    hashes = json.loads(Path(__file__).with_name("reference_hashes.json").read_text())
    if rows["label"].to_pylist() != [config["label"]] * config["count"]:
        raise ValueError(
            "The pinned rows must contain the full 57-image invoice subset"
        )

    for position, image_data in enumerate(rows["image"]):
        raw = image_data.as_py()["bytes"]
        jpeg = io.BytesIO()
        with Image.open(io.BytesIO(raw)) as source:
            source.save(jpeg, format="JPEG")
        if hashlib.sha256(jpeg.getvalue()).hexdigest() != hashes[position]:
            raise ValueError(
                f"Invoice JPEG changed at test row {config['first_row'] + position}"
            )
        jpeg.seek(0)
        with Image.open(jpeg) as source:
            references.append(source.convert("L"))
    return references
