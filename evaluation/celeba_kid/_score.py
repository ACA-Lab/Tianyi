"""Score 100 generated faces against the complete 64-pixel processed CelebA test split."""

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from evaluation.clean_fid.feature_audit import score_references


def write_reference(directory, protocol):
    source = hf_hub_download(
        "eurecom-ds/processed_celeba",
        "data/test-00000-of-00001.parquet",
        revision="b39a7051e70ee3f55d69952967b884acc647db39",
        repo_type="dataset",
    )
    index = 0
    for batch in pq.ParquetFile(source).iter_batches(columns=["image"], batch_size=256):
        for image in batch.column(0).to_pylist():
            (directory / f"celeba-test-{index:05d}.png").write_bytes(image["bytes"])
            index += 1
    if index != protocol["reference_count"]:
        raise ValueError(
            f"Expected {protocol['reference_count']} reference images, got {index}"
        )


if __name__ == "__main__":
    score_references(write_reference)
