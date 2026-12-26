"""Rebuild the five original RGB inputs and their surface clouds from IBRNet RGB-D."""

import hashlib
import io
import json
import os
from pathlib import Path
from zipfile import ZipFile

import gdown
import numpy as np
from PIL import Image

GSO_URL = "https://drive.google.com/uc?id=1tKHhH-L1viCvTuBO1xg--B_ioK7JUrrE"
GSO_SHA256 = "d5451221671f1e6cde403d226a3473762f9f45a322c7154aba806f7243fb1ba9"


def unproject(archive, key, index, rng):
    with archive.open(f"{key}/depth/{index:06d}.png") as src:
        depth = np.asarray(Image.open(src), dtype=np.float64) * 0.001

    def camera(component):
        with archive.open(f"{key}/{component}/{index:06d}.txt") as stream:
            return np.loadtxt(stream, dtype=np.float64).reshape(4, 4)

    intrinsics = camera("intrinsics")
    pose = camera("pose")
    y, x = np.nonzero(np.isfinite(depth) & (depth > 0))
    if len(y) > 5000:
        picked = rng.choice(len(y), 5000, replace=False)
        y, x = y[picked], x[picked]
    z = depth[y, x]
    points = np.column_stack(
        (
            (x - intrinsics[0, 2]) * z / intrinsics[0, 0],
            (y - intrinsics[1, 2]) * z / intrinsics[1, 1],
            z,
        )
    )
    return ((pose[:3, :3] @ points.T).T + pose[:3, 3]).astype(np.float32)


def prepare(archive, fixture, position, output):
    key = fixture["key"]
    name = fixture["object_id"]
    with Image.open(
        io.BytesIO(archive.read(f"{key}/rgb/{fixture['view_indices'][0]:06d}.png"))
    ) as original:
        image = original.convert("RGB")
        image.putalpha(254)
        if hashlib.sha256(image.tobytes()).hexdigest() != fixture["input_rgba_sha256"]:
            raise ValueError(f"{name} RGBA pixels differ from the frozen GSO fixture")
        image.save(output / "inputs" / (name + ".png"))
    seed = 20261022 + position
    view_rng = np.random.default_rng(seed)
    points = np.concatenate(
        [unproject(archive, key, v, view_rng) for v in fixture["view_indices"]]
    )
    # The second selection restarts the RNG at the object seed in the frozen builder.
    chosen = np.random.default_rng(seed).choice(len(points), 20000, replace=False)
    reference = output / "references" / (name + ".npy")
    np.save(
        reference,
        np.ascontiguousarray(points[chosen], dtype=np.float32),
        allow_pickle=False,
    )
    if (
        hashlib.sha256(reference.read_bytes()).hexdigest()
        != fixture["reference_sha256"]
    ):
        raise ValueError(f"{name} reference points differ from the frozen GSO fixture")


def main():
    output = Path("/outputs")
    (output / "inputs").mkdir(exist_ok=True)
    (output / "references").mkdir(exist_ok=True)
    cache = Path(os.environ.get("TORCH_HOME", Path.home() / ".cache/torch")) / "gso"
    cache.mkdir(parents=True, exist_ok=True)
    filename = gdown.cached_download(
        GSO_URL,
        path=str(cache / "google_scanned_objects_renderings.zip"),
        hash="sha256:" + GSO_SHA256,
    )
    fixtures = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    with ZipFile(filename) as archive:
        for position, fixture in enumerate(fixtures):
            prepare(archive, fixture, position, output)


if __name__ == "__main__":
    main()
