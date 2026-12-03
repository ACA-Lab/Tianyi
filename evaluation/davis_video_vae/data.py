"""Recreate the 15 benchmark input MP4s from the DAVIS 2017 validation frames."""

import hashlib
import io
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch
from PIL import Image

URL = "https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip"
ARCHIVE_SHA256 = "e3d0b5b77c3d031b000a19e0e25e3e2cac65d183755601bc2cf066df1a2aa492"


def validation_archive():
    cache = Path(torch.hub.get_dir()) / "datasets/davis2017"
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / "DAVIS-2017-trainval-480p.zip"
    if not archive.is_file():
        torch.hub.download_url_to_file(URL, str(archive), hash_prefix=ARCHIVE_SHA256)
    return archive


def input_clips():
    archive = validation_archive()
    cache = archive.parent
    records = json.loads(Path(__file__).with_name("clips.json").read_text())
    with ZipFile(archive) as source:
        for row in records:
            path = cache / (row["case"] + ".mp4")
            if (
                not path.is_file()
                or hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]
            ):
                sequence = row["case"].split("_", 1)[1]
                prefix = f"DAVIS/JPEGImages/480p/{sequence}/"
                names = sorted(
                    name
                    for name in source.namelist()
                    if name.startswith(prefix) and name.endswith(".jpg")
                )
                with TemporaryDirectory(dir=cache) as temp:
                    work = Path(temp)
                    for index in range(16):
                        member = names[round(index * (len(names) - 1) / 15)]
                        with Image.open(io.BytesIO(source.read(member))) as image:
                            frame = image.convert("RGB").resize(
                                (512, 288), Image.Resampling.LANCZOS
                            )
                            frame.save(
                                work / f"{index:04d}.jpg", quality=95, subsampling=0
                            )
                    clip = work / "input.mp4"
                    subprocess.run(
                        [
                            "ffmpeg",
                            "-hide_banner",
                            "-loglevel",
                            "error",
                            "-framerate",
                            "8",
                            "-i",
                            work / "%04d.jpg",
                            "-frames:v",
                            "16",
                            "-c:v",
                            "libx264",
                            "-crf",
                            "18",
                            "-pix_fmt",
                            "yuv420p",
                            clip,
                        ],
                        check=True,
                    )
                    if hashlib.sha256(clip.read_bytes()).hexdigest() != row["sha256"]:
                        raise ValueError(
                            f"Encoded DAVIS input differs from the recorded clip for {sequence}"
                        )
                    clip.replace(path)
            yield row["case"], path
