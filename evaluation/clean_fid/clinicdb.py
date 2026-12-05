"""Fetch the frozen CVC-ClinicDB sample for the GI FastGAN evaluation."""

import hashlib
import json
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "berkaytrhn/cvc-clinicdb"
REVISION = "07f1aae53befabc313f9435c8b1b9565642a36c8"


def clinicdb_frames(directory):
    manifest = Path(__file__).with_name("clinicdb_frames.jsonl")
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    for position, row in enumerate(rows):
        path = Path(
            hf_hub_download(REPO, row["path"], revision=REVISION, repo_type="dataset")
        )
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(
                f"CVC-ClinicDB frame differs from the frozen sample: {row['path']}"
            )
        shutil.copyfile(path, directory / f"{position:03d}.png")
    return len(rows)
