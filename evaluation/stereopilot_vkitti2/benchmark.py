"""Prepare the fixed VKITTI2 subset and score Mono2Stereo SIoU."""

import argparse
import json
import re
import shutil
import subprocess
from hashlib import file_digest
from pathlib import Path
from tarfile import open as open_tar
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

import cv2
import imageio.v3 as iio
import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe
from PIL import Image, ImageOps

OUTPUT = Path("/outputs")
DATA_URL = (
    "https://download.europe.naverlabs.com/virtual_kitti_2.0.3/vkitti_2.0.3_rgb.tar"
)
PREFIX_SHA = "cca98c5267ff22f9e10a090d1eeaccf600ba05d62adb050fdea0240ebd679808"
VARIATIONS = ("15-deg-left", "15-deg-right", "30-deg-left")
FRAME_COUNT = 81
PROMPT = (
    "A forward-facing dashcam view moving down a synthetic urban road lined with "
    "buildings, trees, and parked cars."
)


def clips():
    for variation in VARIATIONS:
        for index in range(5):
            yield variation, index, f"vkitti2-scene01-{variation}-clip{index:02d}"


def extract_frames(work):
    prefix = work / "vkitti.tar"
    request = Request(DATA_URL, headers={"Range": "bytes=0-536870911"})
    with urlopen(request, timeout=90) as response, prefix.open("wb") as file:
        if response.status != 206:
            raise RuntimeError(
                "Virtual KITTI 2 server did not return the requested range"
            )
        shutil.copyfileobj(response, file)
    with prefix.open("rb") as file:
        if file_digest(file, "sha256").hexdigest() != PREFIX_SHA:
            raise ValueError("Unexpected Virtual KITTI 2 RGB archive SHA-256")
    pattern = re.compile(
        r"Scene01/(15-deg-left|15-deg-right|30-deg-left)/frames/rgb/"
        r"(Camera_[01])/rgb_(\d{5})\.jpg"
    )
    extracted = 0
    with open_tar(prefix, "r|") as archive:
        for member in archive:
            match = pattern.fullmatch(member.name)
            if match is None or not member.isfile():
                continue
            variation, camera, frame = match.groups()
            if int(frame) >= 405:
                continue
            directory = work / variation / camera
            directory.mkdir(parents=True, exist_ok=True)
            (directory / f"{frame}.jpg").write_bytes(archive.extractfile(member).read())
            extracted += 1
            if extracted == 2430:
                return
    raise ValueError(f"Expected 2430 paired source frames, found {extracted}")


def prepare():
    inputs = OUTPUT / "inputs"
    images = OUTPUT / "frames"
    inputs.mkdir(exist_ok=True)
    images.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT) as directory:
        work = Path(directory)
        extract_frames(work)
        for variation, index, name in clips():
            start = index * FRAME_COUNT
            left = work / variation / "Camera_0"
            with Image.open(left / f"{start:05d}.jpg") as frame:
                width, height = frame.size
            size = f"{width + width % 2}x{height + height % 2}"
            raw = work / "clip.yuv"
            # Apply the archived JPEG conversion before lossless H.264 encoding.
            subprocess.run(
                [
                    "/usr/local/ffmpeg/bin/ffmpeg",
                    "-loglevel",
                    "error",
                    "-y",
                    "-framerate",
                    "16",
                    "-start_number",
                    str(start),
                    "-i",
                    left / "%05d.jpg",
                    "-vf",
                    "pad=ceil(iw/2)*2:ceil(ih/2)*2,format=yuv420p",
                    "-frames:v",
                    str(FRAME_COUNT),
                    "-f",
                    "rawvideo",
                    raw,
                ],
                check=True,
            )
            subprocess.run(
                [
                    get_ffmpeg_exe(),
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pixel_format",
                    "yuv420p",
                    "-video_size",
                    size,
                    "-framerate",
                    "16",
                    "-i",
                    raw,
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-crf",
                    "0",
                    "-pix_fmt",
                    "yuv420p",
                    inputs / f"{name}.mp4",
                ],
                check=True,
            )
            (inputs / f"{name}.txt").write_text(PROMPT + "\n")
            for camera in ("Camera_0", "Camera_1"):
                destination = images / name / camera
                destination.mkdir(parents=True, exist_ok=True)
                for offset in range(FRAME_COUNT):
                    with Image.open(
                        work / variation / camera / f"{start + offset:05d}.jpg"
                    ) as frame:
                        prepared = ImageOps.fit(frame.convert("RGB"), (832, 480))
                        prepared.save(destination / f"{offset:03d}.png")


def overlap(a, b):
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def siou(prediction, target, condition):
    # Mono2Stereo applies BGR-to-gray to the RGB arrays used by the benchmark.
    pred_edges = cv2.Canny(cv2.cvtColor(prediction, cv2.COLOR_BGR2GRAY), 100, 200)
    ref_edges = cv2.Canny(cv2.cvtColor(target, cv2.COLOR_BGR2GRAY), 100, 200)
    condition = condition.astype(np.int16)
    pred_delta = np.abs(prediction.astype(np.int16) - condition).astype(np.uint8)
    ref_delta = np.abs(target.astype(np.int16) - condition).astype(np.uint8)
    pred_delta = cv2.cvtColor(pred_delta, cv2.COLOR_BGR2GRAY) > 5
    ref_delta = cv2.cvtColor(ref_delta, cv2.COLOR_BGR2GRAY) > 5
    return 0.75 * overlap(pred_edges, ref_edges) + 0.25 * overlap(pred_delta, ref_delta)


def score():
    cv2.setNumThreads(4)
    scores = {}
    for _, _, name in clips():
        frames = OUTPUT / "frames" / name
        video = OUTPUT / "videos" / f"{name}.mp4"
        values = []
        for index, frame in enumerate(iio.imiter(video)):
            target = iio.imread(frames / "Camera_1" / f"{index:03d}.png")
            condition = iio.imread(frames / "Camera_0" / f"{index:03d}.png")
            values.append(siou(frame, target, condition))
        if len(values) != FRAME_COUNT:
            raise ValueError(f"Expected {FRAME_COUNT} frames in {video}")
        scores[name] = float(np.mean(values))
    mean = float(np.mean(list(scores.values())))
    metrics = {"siou": mean, "clips": len(scores), "per_clip_siou": scores}
    (OUTPUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Mean SIoU {mean:.8f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "score"])
    {"prepare": prepare, "score": score}[parser.parse_args().stage]()
