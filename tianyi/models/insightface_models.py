"""Fetch the detection and recognition files from a pinned InsightFace pack."""

import shutil
from pathlib import Path
from zipfile import ZipFile

from huggingface_hub import hf_hub_download

PACK_FILES = {
    "buffalo_l": {"det_10g.onnx", "w600k_r50.onnx"},
    "antelopev2": {"scrfd_10g_bnkps.onnx", "glintr100.onnx"},
}


def extract_pack(root, name, *, filenames=None):
    archive_path = hf_hub_download(
        "vladmandic/insightface-faceanalysis",
        f"{name}.zip",
        revision="2a5ab1b5a9dd9d2d2b682a3950fb47b4aeb5a74d",
    )
    if filenames is None:
        filenames = PACK_FILES[name]
    destination = root / "models" / name
    destination.mkdir(parents=True)
    with ZipFile(archive_path) as archive:
        for member in archive.infolist():
            filename = Path(member.filename).name
            if filename in filenames:
                with (
                    archive.open(member) as source,
                    (destination / filename).open("wb") as target,
                ):
                    shutil.copyfileobj(source, target)
