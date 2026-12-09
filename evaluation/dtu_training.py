"""Extract and verify selected members of the public preprocessed DTU archive."""

import subprocess
from hashlib import sha256

from huggingface_hub import hf_hub_download


def fetch_dataset(dataset_source, files, assets):
    missing = [name for name in files if not (assets / name).is_file()]
    if missing:
        archive = hf_hub_download(**dataset_source)
        assets.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "bsdtar",
                "-xf",
                archive,
                "-C",
                str(assets),
                "--strip-components",
                "2",
                *(f"mvs_training/dtu/{name}" for name in missing),
            ],
            check=True,
        )
    for name, digest in files.items():
        if sha256((assets / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"DTU fixture changed: {name}")
