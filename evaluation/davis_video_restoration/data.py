"""Rebuild paired 17-frame RGB restoration windows from DAVIS 2017 validation."""

import io
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image

from evaluation.davis_video_vae.data import validation_archive
from tianyi.models.video_frames import ffmpeg_executable

WINDOWS = (
    (0, "bike-packing", 0),
    (24, "car-shadow", 0),
    (49, "goat", 0),
    (74, "loading", 16),
    (99, "soapbox", 82),
)


def ffmpeg(*args):
    subprocess.run(
        [
            ffmpeg_executable(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            *map(str, args),
        ],
        check=True,
    )


def prepare_target(archive, frames, sequence, start, target):
    for i in range(17):
        name = f"DAVIS/JPEGImages/480p/{sequence}/{i + start:05d}.jpg"
        with Image.open(io.BytesIO(archive.read(name))) as image:
            image.convert("RGB").save(frames / f"frame{i:02d}.png")
    reference = frames / "reference.mp4"
    ffmpeg(
        "-threads",
        1,
        "-framerate",
        24,
        "-start_number",
        0,
        "-i",
        frames / "frame%02d.png",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        18,
        "-pix_fmt",
        "yuv420p",
        "-threads",
        15,
        reference,
    )
    ffmpeg(
        "-i",
        reference,
        "-filter_threads",
        1,
        "-vf",
        "scale=576:320:force_original_aspect_ratio=increase:flags=lanczos,crop=576:320,setsar=1",
        "-an",
        "-r",
        24,
        "-frames:v",
        17,
        "-c:v",
        "ffv1",
        "-level",
        3,
        "-threads",
        1,
        "-pix_fmt",
        "rgb24",
        target,
    )


def prepare_cases(config, output):
    cases = []
    spec = config["degradation"]
    decode_flags = ["-cpuflags", "0"] if spec.get("scalar_ffmpeg") else []
    with ZipFile(validation_archive()) as archive, TemporaryDirectory() as temp:
        frames = Path(temp)
        for position, sequence, start in WINDOWS:
            folder = output / f"{position:03d}"
            guides = folder / "guides"
            guides.mkdir(parents=True, exist_ok=True)
            target, degraded = folder / "target.mkv", folder / "degraded.mp4"
            prepare_target(archive, frames, sequence, start, target)
            ffmpeg(
                *decode_flags,
                "-threads",
                1,
                "-i",
                target,
                "-vf",
                spec["filter"],
                "-frames:v",
                17,
                "-an",
                "-c:v",
                "libx264",
                "-crf",
                spec["crf"],
                "-pix_fmt",
                "yuv420p",
                "-threads",
                10,
                # Match the AVX2 encoder used to create the DAVIS guide frames.
                "-x264-params",
                "asm=avx2",
                degraded,
            )
            ffmpeg(
                *decode_flags,
                "-threads",
                1,
                "-i",
                degraded,
                "-frames:v",
                17,
                "-vsync",
                0,
                guides / "guide_%03d.png",
            )
            cases.append(
                {
                    "position": position,
                    "sequence": sequence,
                    "frames": guides,
                    "target": target,
                    "seed": 42 + position,
                    "output": folder / "restored.mp4",
                }
            )
    return cases
