"""Score the fixed 100-class ImageNet validation sample with CPU Clean-FID."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from cleanfid.fid import (
    build_feature_extractor,
    fid_from_feats,
    get_files_features,
    kernel_distance,
)
from huggingface_hub import hf_hub_download

from evaluation.clean_fid.metrics import prepare_inception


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


def main():
    output = Path("/outputs")
    manifest = json.loads(Path(__file__).with_name("references.json").read_text())
    generated = sorted((output / "generated").glob("*.png"))
    names = [
        f"sample_{index:03d}_seed{42 + index}_label{row['label']:04d}.png"
        for index, row in enumerate(manifest["references"])
    ]
    if [path.name for path in generated] != names:
        raise ValueError("Generated images must match all 100 frozen labels and seeds")
    references = prepare_references(output / "references", manifest)
    prepare_inception()
    np.random.seed(42)
    device = torch.device("cpu")
    extractor = build_feature_extractor("clean", device=device, use_dataparallel=False)
    fake, real = (
        get_files_features(
            [str(path) for path in paths],
            model=extractor,
            num_workers=0,
            batch_size=32,
            device=device,
            mode="clean",
        )
        for paths in (generated, references)
    )
    result = {
        "fid": float(fid_from_feats(fake, real)),
        "kid": float(
            kernel_distance(fake, real, num_subsets=100, max_subset_size=1000)
        ),
        "generated_count": len(fake),
        "reference_count": len(real),
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
