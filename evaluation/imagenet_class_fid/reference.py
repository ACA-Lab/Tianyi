"""Extract the frozen validation JPEGs for class-conditioned FID runs."""

import csv
import hashlib
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

DATASET = "benjamin-paine/imagenet-1k-256x256"
REVISION = "1bd0400450249a7fe90c0aece37d0d03e7ea956a"


def write_references(output, manifest="reference.csv"):
    with Path(__file__).with_name(manifest).open() as file:
        rows = {row["filename"]: row for row in csv.DictReader(file)}
    count = len(rows)
    output.mkdir(exist_ok=True, parents=True)
    for shard in range(2):
        path = hf_hub_download(
            DATASET,
            f"data/validation-{shard:05d}-of-00002.parquet",
            revision=REVISION,
            repo_type="dataset",
        )
        for batch in pq.ParquetFile(path).iter_batches(
            columns=["label", "image"], batch_size=64
        ):
            for label, image in zip(batch["label"], batch["image"], strict=True):
                name = Path(image["path"].as_py()).name
                if name not in rows:
                    continue
                record = rows.pop(name)
                jpeg = image["bytes"].as_py()
                if (
                    label.as_py() != int(record["class_label"])
                    or hashlib.sha256(jpeg).hexdigest() != record["sha256"]
                ):
                    raise ValueError(f"ImageNet reference mismatch for {name}")
                filename = (
                    record.get("output")
                    or f"{int(record['class_label']) // 10:03d}.jpg"
                )
                (output / filename).write_bytes(jpeg)
    if rows:
        raise ValueError(f"Missing ImageNet validation references: {', '.join(rows)}")
    return count


if __name__ == "__main__":
    write_references(Path("/outputs/reference"))
