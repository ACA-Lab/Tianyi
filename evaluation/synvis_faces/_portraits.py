"""Resolve the Syn-Vis headshot files selected by the two-image editing benchmarks."""

import json
from pathlib import Path

from huggingface_hub import hf_hub_download

DATASET = {
    "repo_id": "retowyss/Syn-Vis-v0",
    "repo_type": "dataset",
    "revision": "100262732989e77f38cd831d70a376a93735006a",
}


def portrait_pairs():
    return json.loads(Path(__file__).with_name("pairs.json").read_text())


def portrait_bytes(filename):
    return Path(
        hf_hub_download(**DATASET, filename=f"images/headshot/{filename}")
    ).read_bytes()
