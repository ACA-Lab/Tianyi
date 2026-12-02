"""Decode the pinned Nouns Parquet in the order used for cross-collection scoring."""

import hashlib
from io import BytesIO

import pyarrow.parquet as parquet
from huggingface_hub import hf_hub_download
from PIL import Image

DATASET = "m1guelpf/nouns"
REVISION = "505bb434cc751d0b5158ae82f368a7c63e7a94c6"
FILE = "data/train-00000-of-00001-72206f7d9a3e29b2.parquet"
RASTER_DIGESTS = {
    32: "72f4edecf929522258bd0ddc11205a8413c6be8e424f03b89057da32a9a37c66",
    256: "6e7d20ee3a461b53e168e0ce1c9c62d897589ea968113affe24e4f7ddd961300",
}


def reference_images(size):
    file = hf_hub_download(DATASET, FILE, revision=REVISION, repo_type="dataset")
    seen = set()
    ordered = hashlib.sha256()
    for batch in parquet.ParquetFile(file).iter_batches(
        columns=["image"], batch_size=256
    ):
        for row in batch.to_pylist():
            with Image.open(BytesIO(row["image"]["bytes"])) as image:
                small = image.convert("RGB").resize((32, 32), Image.Resampling.NEAREST)
            key = hashlib.sha256(small.tobytes()).digest()
            if key in seen:
                continue
            seen.add(key)
            raster = (
                small
                if size == 32
                else small.resize((size, size), Image.Resampling.NEAREST)
            )
            ordered.update(hashlib.sha256(raster.tobytes()).digest())
            yield raster
    if len(seen) != 49859 or ordered.hexdigest() != RASTER_DIGESTS[size]:
        raise ValueError(
            "The decoded reference images differ from the frozen Nouns pixel sequence"
        )
