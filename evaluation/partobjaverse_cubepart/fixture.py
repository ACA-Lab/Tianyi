"""Download the frozen PartObjaverse-Tiny mesh and face labels."""

import hashlib
from pathlib import Path
from zipfile import ZipFile

UID = "2084a523a5df4567844524afef5912db"
PARTS = ("Body", "Tire Axles", "Fuel Tank", "Tire", "Seat", "Steering Wheel", "Frame")
DATASET = "yhyang-myron/PartObjaverse-Tiny"
REVISION = "86509c37429a4df292d7f22f4d00f5cd7993a5a2"
ASSETS = (
    ("mesh", "glb", "f94c960d7035cb28bb69ad8153268123dd01726bdf29d724846e6653ad418539"),
    (
        "semantic_gt",
        "npy",
        "dc90206ffd9531f38ccce78d052d68c2e97e856e82ae7057c0840aaee5a37c77",
    ),
)


def prepare(directory):
    from huggingface_hub import hf_hub_download

    directory.mkdir(exist_ok=True)
    for role, extension, sha256 in ASSETS:
        name = f"{UID}.{extension}"
        folder = f"PartObjaverse-Tiny_{role}"
        archive = hf_hub_download(
            DATASET, f"{folder}.zip", repo_type="dataset", revision=REVISION
        )
        with ZipFile(archive) as source:
            payload = source.read(f"{folder}/{name}")
        if hashlib.sha256(payload).hexdigest() != sha256:
            raise ValueError(f"Unexpected PartObjaverse-Tiny asset: {folder}/{name}")
        (directory / name).write_bytes(payload)


if __name__ == "__main__":
    prepare(Path("/outputs/dataset"))
