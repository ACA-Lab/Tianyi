"""Prepare the frozen left and right Virtual KITTI 2 clips."""

import hashlib
import json
import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

from PIL import Image, ImageOps

from evaluation.vkitti2_future.evaluate import URL

VARIATIONS = ("15-deg-left", "15-deg-right", "30-deg-left")
FRAMES = 81
CLIPS = 5
PREFIX_BYTES = 512 * 1024 * 1024
PREFIX_SHA256 = "cca98c5267ff22f9e10a090d1eeaccf600ba05d62adb050fdea0240ebd679808"
PROMPT = (
    "A forward-facing dashcam view moving down a synthetic urban road lined "
    "with buildings, trees, and parked cars."
)


def extract_frames(work):
    wanted = {
        f"Scene01/{variation}/frames/rgb/Camera_{camera}/rgb_{index:05d}.jpg"
        for variation in VARIATIONS
        for camera in (0, 1)
        for index in range(FRAMES * CLIPS)
    }
    tar_path = work / "rgb.tar"
    request = Request(URL, headers={"Range": f"bytes=0-{PREFIX_BYTES - 1}"})
    digest = hashlib.sha256()
    remaining = PREFIX_BYTES
    with urlopen(request, timeout=120) as response, tar_path.open("wb") as target:
        while remaining and (block := response.read(min(remaining, 4 * 1024 * 1024))):
            digest.update(block)
            target.write(block)
            remaining -= len(block)
    if remaining or digest.hexdigest() != PREFIX_SHA256:
        raise ValueError("Virtual KITTI 2 RGB archive differs from the frozen prefix")

    with tarfile.open(tar_path, "r|") as archive:
        for member in archive:
            if member.name in wanted:
                dest = work / member.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as source:
                    dest.write_bytes(source.read())
                wanted.remove(member.name)
                if not wanted:
                    return
    raise ValueError(f"Missing {len(wanted)} frozen Virtual KITTI 2 frames")


def prepare_clip(raw, output, variation, number):
    clip = f"vkitti2-scene01-{variation}-clip{number:02d}"
    frame_root = raw / "Scene01" / variation / "frames/rgb"
    start = number * FRAMES
    for eye in (0, 1):
        images = output / f"camera_{eye}" / clip
        images.mkdir(parents=True, exist_ok=True)
        for i in range(FRAMES):
            with Image.open(
                frame_root / f"Camera_{eye}/rgb_{start + i:05d}.jpg"
            ) as image:
                ImageOps.fit(image.convert("RGB"), (832, 480)).save(
                    images / f"{i:03d}.png", compress_level=3
                )
    video = output / "inputs" / f"{clip}.mp4"
    video.parent.mkdir(parents=True, exist_ok=True)
    # Pad the odd source height to an even value for yuv420p.
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-framerate",
            "16",
            "-start_number",
            str(start),
            "-i",
            frame_root / "Camera_0/rgb_%05d.jpg",
            "-frames:v",
            str(FRAMES),
            "-vf",
            "pad=iw:ih+1:0:0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "0",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            video,
        ],
        check=True,
    )
    return {
        "video": str(video),
        "prompt": PROMPT,
        "seed": 42 + VARIATIONS.index(variation) * CLIPS + number,
        "output": str(output / "videos" / f"{clip}.mp4"),
    }


def prepare(output):
    with TemporaryDirectory(prefix="vkitti2-stereo-") as directory:
        work = Path(directory)
        extract_frames(work)
        requests = [
            prepare_clip(work, output, variation, clip)
            for variation in VARIATIONS
            for clip in range(CLIPS)
        ]
    (output / "requests.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in requests)
    )
