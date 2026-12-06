"""Animate a reference image with the Wan2.2 I2V INT8 W8A8 experts."""

import hashlib
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub.constants import HF_HOME
from PIL import Image

from tianyi.models.comfy_video import download_weight, run_image_workflow
from tianyi.models.video_diffusion import write_video


def resolve_weight(spec):
    archive = os.environ.get("TIANYI_WAN_INT8_SOURCE")
    if not archive or spec["folder"] != "diffusion_models":
        return download_weight(spec)

    digest = spec["sha256"]
    cache = Path(HF_HOME) / "wan22-int8-w8a8" / digest
    path = cache / spec["filename"]
    if path.is_file():
        return path

    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache) as directory:
        download = Path(directory) / path.name
        subprocess.run(
            ["rclone", "copyto", f"{archive.rstrip('/')}/{path.name}", download],
            check=True,
        )
        checksum = hashlib.sha256()
        with download.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                checksum.update(block)
        if checksum.hexdigest() != digest:
            raise ValueError(f"Unexpected checkpoint contents for {path.name}")
        download.replace(path)
    return path


def frames_from_pngs(paths):
    for path in sorted(paths):
        with Image.open(path) as image:
            yield image.convert("RGB")


def encode_video(files, output):
    write_video(frames_from_pngs(files), output, fps=8)


if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="304",
        prompt_node="301",
        seed_nodes=("400",),
        save_node="403",
        copy_input=True,
        resolve=resolve_weight,
        encode=encode_video,
    )
