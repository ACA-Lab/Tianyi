"""Materialize fixed ImageNet validation references from pinned Parquet shards."""

import hashlib

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download


def prepare_references(folder, manifest):
    folder.mkdir(exist_ok=True)
    for shard in manifest["shards"]:
        expected = {
            row["source"]: row
            for row in manifest["references"]
            if row["shard"] == shard
        }
        downloaded = hf_hub_download(
            **manifest["dataset"], filename=shard, repo_type="dataset"
        )
        parquet = pq.ParquetFile(downloaded)
        for index in range(parquet.num_row_groups):
            metadata = parquet.read_row_group(index, columns=["image.path", "label"])
            paths = metadata["image"].combine_chunks().field("path").to_pylist()
            selected = [(i, name) for i, name in enumerate(paths) if name in expected]
            if not selected:
                continue
            images = parquet.read_row_group(index, columns=["image.bytes"])["image"]
            images = images.combine_chunks().field("bytes")
            for i, name in selected:
                row = expected.pop(name)
                data = images[i].as_py()
                if (
                    metadata["label"][i].as_py() != row["label"]
                    or hashlib.sha256(data).hexdigest() != row["sha256"]
                ):
                    raise ValueError(f"ImageNet reference changed: {name}")
                (folder / row["file"]).write_bytes(data)
            if not expected:
                break
        if expected:
            raise ValueError(f"{shard} is missing {len(expected)} validation images")
    return [folder / row["file"] for row in manifest["references"]]
