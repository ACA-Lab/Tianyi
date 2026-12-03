"""The 100 validation questions used by the A100 PIQA runs."""

import random

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download


def questions():
    source = hf_hub_download(
        "lighteval/piqa",
        "plain_text/validation-00000-of-00001.parquet",
        repo_type="dataset",
        revision="41782e6bf0ef7de82a2ca8a9feb1dca042837fae",
    )
    rows = pq.read_table(source).to_pylist()
    return [
        dict(index=i, **rows[i])
        for i in sorted(random.Random(42).sample(range(len(rows)), 100))
    ]
