"""Download the frozen SpatialGen fixture and score its output."""

import hashlib
import json
import math
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image

FIXTURE = {
    "layout.jpg": (
        "scene_00000/layout_semantic/frame_0.jpg",
        "d11219ca12868a210d1a8e3d5a32bc84db7d94995a2648c17cc54cf25a37e07c",
    ),
    "reference.jpg": (
        "scene_00000/rgb/frame_0.jpg",
        "0201f2fe3b3ce37a4e4a05499f944c631d9c92f187634afc622aeecb4707ec28",
    ),
}


def prepare(directory):
    archive = hf_hub_download(
        "manycore-research/SpatialGen-Testset",
        "scenes.zip",
        repo_type="dataset",
        revision="ccd2531318107e233b66fde986904d55cda4c950",
    )
    with ZipFile(archive) as scenes:
        for output, (member, digest) in FIXTURE.items():
            data = scenes.read(member)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Unexpected SpatialGen fixture content for {member}")
            (directory / output).write_bytes(data)


def score(directory):
    with Image.open(directory / "generated.png") as image:
        prediction = np.asarray(image.convert("RGB"), dtype=np.float64) / 255
    with Image.open(directory / "reference.jpg") as image:
        reference = (
            np.asarray(image.convert("RGB").resize((512, 512)), dtype=np.float64) / 255
        )
    if prediction.shape != reference.shape:
        raise ValueError("Expected a 512 × 512 generated image")
    mse = float(np.mean((prediction - reference) ** 2))
    metrics = {"sample_count": 1, "psnr_db": 10 * math.log10(1 / mse), "mse": mse}
    report = json.dumps(metrics, indent=2)
    (directory / "metrics.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    commands = {"prepare": prepare, "score": score}
    commands[sys.argv[1]](Path(sys.argv[2]))
