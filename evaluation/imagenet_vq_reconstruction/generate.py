"""Reconstruct the frozen 100 ImageNet validation images with VQGAN."""

import argparse
import io
import json
import random
from importlib import import_module
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image


def images():
    path = hf_hub_download(
        "CVPROJ25/imagenet_test_original_subset_1000_balanced",
        "data/train-00000-of-00001.parquet",
        repo_type="dataset",
        revision="8d68525f083810bd0d66cd106429f83182c33721",
    )
    table = pq.read_table(path, columns=["__key__", "jpg"])
    selection = sorted(random.Random(42).sample(range(len(table)), 100))
    for row in table.take(selection).to_pylist():
        with Image.open(io.BytesIO(row["jpg"]["bytes"])) as source:
            yield row["__key__"], source.convert("RGB")


def main(*, model_package="tianyi.models"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs"))
    args = parser.parse_args()
    infer = import_module(f"{model_package}.{args.model}.infer")
    model = infer.load_model()
    references, reconstructions = (
        args.output_dir / name for name in ("reference", "reconstructed")
    )
    references.mkdir(exist_ok=True)
    reconstructions.mkdir(exist_ok=True)
    with (args.output_dir / "images.jsonl").open("w") as manifest:
        for i, (image_id, image) in enumerate(images()):
            name = f"{i:03d}.png"
            infer.fit(image).save(references / name)
            infer.reconstruct(model, image).save(reconstructions / name)
            manifest.write(json.dumps({"file": name, "image_id": image_id}) + "\n")


if __name__ == "__main__":
    main()
