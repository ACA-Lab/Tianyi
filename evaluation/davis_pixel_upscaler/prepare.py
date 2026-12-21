"""Rebuild the four DAVIS diagnostic clips and their ×2 and ×4 guides."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import av
import numpy as np
from PIL import Image

from evaluation.davis_video_restoration.data import ffmpeg, prepare_target
from evaluation.davis_video_vae.data import validation_archive

WINDOWS = (
    (0, "bike-packing", 0),
    (4, "blackswan", 0),
    (49, "goat", 0),
    (99, "soapbox", 82),
)
SIZES = {2: ((288, 160), (576, 320)), 4: ((160, 96), (640, 384))}
PADDING = 32
NFRAMES = 17


def make_guide(target, scale, video, guides, temp):
    width, height = SIZES[scale][0]
    if scale == 2:
        source = (
            "-i",
            target,
            "-vf",
            f"fps=24,scale={width}:{height}:flags=lanczos,setsar=1",
        )
    else:
        with av.open(str(target)) as container:
            for index, frame in enumerate(container.decode(video=0)):
                rgb = frame.to_ndarray(format="rgb24")
                padded = np.pad(
                    rgb,
                    ((PADDING, PADDING), (PADDING, PADDING), (0, 0)),
                    mode="reflect",
                )
                Image.fromarray(padded).resize(
                    (width, height), Image.Resampling.LANCZOS
                ).save(temp / f"x4-{index:03d}.png")
        source = ("-framerate", 24, "-i", temp / "x4-%03d.png")
    ffmpeg(
        *source,
        "-frames:v",
        NFRAMES,
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        18,
        "-pix_fmt",
        "yuv420p",
        "-threads:v",
        height // 32,
        # Match the AVX2 encoder used for the reference guide frames.
        "-x264-params",
        "asm=avx2",
        video,
    )
    guides.mkdir(parents=True, exist_ok=True)
    ffmpeg("-i", video, "-frames:v", NFRAMES, "-vsync", 0, guides / "guide_%03d.png")


def prepare(output):
    requests = {scale: [] for scale in SIZES}
    with ZipFile(validation_archive()) as archive, TemporaryDirectory() as directory:
        temp = Path(directory)
        for pos, sequence, start in WINDOWS:
            sample = output / f"{pos:03d}"
            sample.mkdir(parents=True, exist_ok=True)
            target = sample / "target.mkv"
            prepare_target(archive, temp, sequence, start, target)
            for scale in SIZES:
                guides = sample / f"guide_x{scale}"
                make_guide(target, scale, sample / f"input_x{scale}.mp4", guides, temp)
                requests[scale].append(
                    {
                        "guides": str(guides),
                        "seed": 42 + pos,
                        "output": str(sample / f"output_x{scale}.mp4"),
                    }
                )
    for scale, entries in requests.items():
        (output / f"requests_x{scale}.jsonl").write_text(
            "".join(json.dumps(item) + "\n" for item in entries)
        )


if __name__ == "__main__":
    prepare(Path("/outputs"))
