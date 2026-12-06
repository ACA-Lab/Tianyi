"""Recreate the selected WikiArt references from the dataset's Parquet shards."""

import csv
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from PIL import Image
from torch.hub import download_url_to_file

RELEASE = "https://huggingface.co/datasets/huggan/wikiart/resolve/d559852d2b232e0fcf195e775866964f0564f2b5"


def write_reference(content, path, digest):
    # The dataset viewer encoded JPEGs with Pillow before the archive resized them.
    with Image.open(io.BytesIO(content)) as image:
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG")
    if hashlib.sha256(buffer.getvalue()).hexdigest() != digest:
        raise ValueError(f"WikiArt reference changed: {path.name}")
    buffer.seek(0)
    with Image.open(buffer) as image:
        rgb = image.convert("RGB")
        size = 256
        # The archived Pillow resize ran its vertical pass first for tall images.
        if rgb.height - size > max(0, 2 * (rgb.width - size)):
            rgb = rgb.resize((rgb.width, size), Image.Resampling.LANCZOS)
        rgb.resize((size, size), Image.Resampling.LANCZOS).save(path)


def wikiart_paintings(directory):
    manifest = Path(__file__).with_name("wikiart_paintings.csv")
    with manifest.open(newline="") as stream:
        selected = {
            int(entry["row"]): (directory / f"{position:04d}.png", entry["sha256"])
            for position, entry in enumerate(csv.DictReader(stream))
        }
    count = len(selected)
    index = 0
    with TemporaryDirectory() as work:
        shard = Path(work) / "train.parquet"
        for shard_index in range(10):
            name = f"data/train-{shard_index:05d}-of-00072.parquet"
            download_url_to_file(f"{RELEASE}/{name}", str(shard), progress=False)
            parquet = pq.ParquetFile(shard)
            for batch in parquet.iter_batches(batch_size=16, columns=["image.bytes"]):
                images = batch.column(0).field("bytes")
                for i in range(len(images)):
                    if index in selected:
                        write_reference(images[i].as_py(), *selected.pop(index))
                    index += 1
            parquet.close()
    if selected:
        raise ValueError(f"Missing {len(selected)} WikiArt reference rows")
    return count
