"""Fetch the frozen input and held-out reference frames from the Neu3D mirror."""

import hashlib
import json
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

from evaluation.dimensionx_neu3d.evaluate_MLU590 import PROTOCOL


def prepare(root):
    config = json.loads(PROTOCOL.read_text())
    root.mkdir(parents=True, exist_ok=True)
    for name, expected in config["files"].items():
        source = Path(
            hf_hub_download(
                **config["dataset"], filename=f"{config['directory']}/{name}"
            )
        )
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Neu3D frame changed: {name}")
        shutil.copyfile(source, root / name)


if __name__ == "__main__":
    prepare(Path("/outputs/inputs"))
