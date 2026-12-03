"""Build five paired spatial-defocus clips from the Blender Foundation source."""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch

from evaluation.davis_video_restoration.data import ffmpeg

SOURCE_NAME = "bbb_sunflower_1080p_30fps_normal.mp4"
SOURCE_URL = f"https://download.blender.org/demo/movies/BBB/{SOURCE_NAME}.zip"
ZIP_SHA256 = "e320fef389ec749117d0c1583945039266a40f25483881c2ff0d33207e62b362"
CLIP_LENGTH = 33

TO_LINEAR = "zscale=matrixin=bt709:primariesin=bt709:transferin=bt709:matrix=gbr:primaries=bt709:transfer=linear,format=gbrpf32le"
FROM_LINEAR = "zscale=matrixin=gbr:primariesin=bt709:transferin=linear:matrix=bt709:primaries=bt709:transfer=bt709"


def cases():
    return json.loads(Path(__file__).with_name("cases.json").read_text())


def source_video():
    cache = Path(torch.hub.get_dir()) / "datasets/bbb"
    cache.mkdir(parents=True, exist_ok=True)
    source = cache / SOURCE_NAME
    if not source.exists():
        archive = source.with_suffix(".mp4.zip")
        if not archive.exists():
            torch.hub.download_url_to_file(SOURCE_URL, archive, hash_prefix=ZIP_SHA256)
        with TemporaryDirectory(dir=cache) as directory:
            video = Path(directory) / SOURCE_NAME
            with (
                ZipFile(archive) as zipfile,
                zipfile.open(SOURCE_NAME) as stream,
                video.open("wb") as dest,
            ):
                shutil.copyfileobj(stream, dest)
            video.replace(source)
    return source


def frame_indices(start):
    return [start + (i * 5 + 2) // 4 for i in range(CLIP_LENGTH)]


def extract(video, clips, output, *, blurred):
    indices = [index for row in clips for index in frame_indices(row["start_frame"])]
    select = "+".join(f"eq(n\\,{index})" for index in indices)
    filters = [f"select='{select}'", "setpts=N/(24*TB)", TO_LINEAR]
    if blurred:
        filters.append("gblur=sigma=6.0:steps=3")
    filters.extend((FROM_LINEAR, "scale=576:320:flags=lanczos", "format=rgb24"))
    name = "guide" if blurred else "reference"
    with TemporaryDirectory(dir=output) as temporary:
        folder = Path(temporary)
        ffmpeg(
            "-i",
            video,
            "-vf",
            ",".join(filters),
            "-vsync",
            0,
            "-frames:v",
            len(indices),
            "-start_number",
            0,
            folder / "%03d.png",
        )
        for position, row in enumerate(clips):
            target = output / row["clip"] / name
            target.mkdir(parents=True, exist_ok=True)
            for index in range(CLIP_LENGTH):
                (folder / f"{position * CLIP_LENGTH + index:03d}.png").replace(
                    target / f"{index:03d}.png"
                )


def prepare(output):
    clips = cases()
    video = source_video()
    for blurred in (False, True):
        extract(video, clips, output, blurred=blurred)
    with (output / "requests.jsonl").open("w") as stream:
        for row in clips:
            path = output / row["clip"]
            request = {
                "guides": str(path / "guide"),
                "prompt": row["prompt"],
                "seed": 1106,
                "output": str(path / "restored.mp4"),
            }
            stream.write(json.dumps(request) + "\n")


if __name__ == "__main__":
    prepare(Path("/outputs"))
