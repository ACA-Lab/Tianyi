"""Build paired DAVIS relighting clips with a directional ball and planar target."""

import io
import math
import subprocess
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

from evaluation.davis_video_vae.data import validation_archive

SIZE = (1280, 704)
WINDOWS = (
    (0, "bike-packing", 18, 45, "the front-right"),
    (8, "blackswan", 8, 90, "the right"),
    (16, "bmx-trees", 23, 135, "the back-right"),
    (24, "car-shadow", 3, 180, "behind"),
    (32, "cows", 35, 225, "the back-left"),
)


def crop_frame(archive, sequence, index):
    path = f"DAVIS/JPEGImages/480p/{sequence}/{index:05d}.jpg"
    with Image.open(io.BytesIO(archive.read(path))) as jpeg:
        image = jpeg.convert("RGB")
    width, height = image.size
    aspect = SIZE[0] / SIZE[1]
    if width / height > aspect:
        span = round(height * aspect)
        left = (width - span) // 2
        bounds = (left, 0, left + span, height)
    else:
        span = round(width / aspect)
        top = (height - span) // 2
        bounds = (0, top, width, top + span)
    return np.asarray(image.crop(bounds).resize(SIZE, Image.Resampling.LANCZOS))


def ball_patch(theta):
    y, x = np.mgrid[:143, :143]
    sx, sy = (x - 71.5) / 23.5, (y - 48) / 23.5
    radius = sx * sx + sy * sy
    sz = np.sqrt(np.maximum(0, 1 - radius))
    elevation = math.radians(32)
    lx, ly = (
        math.cos(elevation) * math.cos(theta),
        math.cos(elevation) * math.sin(theta),
    )
    diffuse = np.maximum(0, sx * lx + sy * ly + sz * math.sin(elevation))
    sphere = (0.18 + 0.82 * diffuse) * 0.94 * 255
    patch = np.full((143, 143, 3), 173, dtype=np.float32)
    patch[radius <= 1] = sphere[radius <= 1, None]
    image = Image.fromarray(patch.clip(0, 255).astype(np.uint8))
    cx, cy = 71.5 - 21 * math.cos(theta), 91 - 21 * math.sin(theta)
    ImageDraw.Draw(image, "RGBA").ellipse(
        (cx - 23, cy - 7, cx + 23, cy + 7), fill=(75, 75, 75, 115)
    )
    return image


def with_ball(frame, patch):
    image = Image.fromarray(frame)
    image.paste(patch, (SIZE[0] - 143 - 22, 22))
    return np.asarray(image)


def exposure_field(theta):
    width, height = SIZE
    yy, xx = np.mgrid[:height, :width]
    x, y = 2 * (xx + 0.5) / width - 1, 2 * (yy + 0.5) / height - 1
    field = 1 + 0.35 * (x * math.cos(theta) + y * math.sin(theta))
    return np.clip(field, 0.65, 1.35).astype(np.float32)[:, :, None]


def relight(frame, gain):
    srgb = frame.astype(np.float32) / 255
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    tinted = np.clip(
        linear * gain * np.array([1.10, 1.02, 0.88], dtype=np.float32), 0, 1
    )
    encoded = np.where(
        tinted <= 0.0031308, 12.92 * tinted, 1.055 * np.power(tinted, 1 / 2.4) - 0.055
    )
    return np.clip(np.rint(encoded * 255), 0, 255).astype(np.uint8)


def encode(path, frames, *, avx2=False, ffmpeg="ffmpeg"):
    command = [
        ffmpeg,
        *(("-cpuflags", "-avx512") if avx2 else ()),
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1280x704",
        "-r",
        "24",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-threads",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-video_track_timescale",
        "24000",
        "-movflags",
        "+faststart",
        *(("-x264-params", "asm=avx2") if avx2 else ()),
        str(path),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        with process.stdin as pipe:
            for frame in frames:
                pipe.write(frame.tobytes())
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)


def prepare_cases(output, *, avx2=False, ffmpeg="ffmpeg"):
    cases = []
    with ZipFile(validation_archive()) as archive:
        for position, seq, start, rotation, direction in WINDOWS:
            folder = output / seq
            folder.mkdir(parents=True, exist_ok=True)
            source, guide, target = (
                folder / f"{name}.mp4" for name in ("source", "guide", "target")
            )
            theta = math.radians(rotation - 90)
            gain, patch = exposure_field(theta), ball_patch(theta)
            frames = [crop_frame(archive, seq, i) for i in range(start, start + 33)]
            encode(source, frames, avx2=avx2, ffmpeg=ffmpeg)
            encode(
                guide,
                (with_ball(frame, patch) for frame in frames),
                avx2=avx2,
                ffmpeg=ffmpeg,
            )
            encode(
                target,
                (relight(frame, gain) for frame in frames),
                avx2=avx2,
                ffmpeg=ffmpeg,
            )
            cases.append(
                {
                    "sequence": seq,
                    "direction": direction,
                    "seed": 42 + position,
                    "prompt": f"relight the video to match the light-direction ball. hard directional sunlight from {direction}",
                    "source": source,
                    "video": guide,
                    "target": target,
                    "output": folder / "relit.mp4",
                }
            )
    return cases
