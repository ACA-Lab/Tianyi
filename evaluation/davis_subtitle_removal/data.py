"""Render the synthetic subtitle inputs and return their paired clean DAVIS crops."""

import io
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from evaluation.davis_video_vae.data import validation_archive


def subtitle_clip(source, sequence, text, path, font, *, encoder_args=()):
    bounds = font.getbbox(text, stroke_width=2)
    left, top, right, bottom = bounds
    x = (720 - (right - left)) // 2 - left
    y = 480 - 18 - (bottom - top) - top
    roi = (x + left - 4, y + top - 4, x + right + 4, y + bottom + 4)
    targets = []
    command = [
        "/opt/tianyi/ffmpeg44/bin/ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "720x480",
        "-framerate",
        "24",
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        *encoder_args,
        path,
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for index in range(49):
            member = f"DAVIS/JPEGImages/480p/{sequence}/{index:05d}.jpg"
            with Image.open(io.BytesIO(source.read(member))) as image:
                start = (image.width - 720) // 2
                clean = image.convert("RGB").crop((start, 0, start + 720, 480))
            targets.append(np.asarray(clean))
            overlay = clean.copy()
            ImageDraw.Draw(overlay).text(
                (x, y),
                text,
                font=font,
                fill="white",
                stroke_width=2,
                stroke_fill="black",
            )
            encoder.stdin.write(overlay.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise subprocess.CalledProcessError(encoder.returncode, command)
    return np.stack(targets), roi


def clips(folder, *, encoder_args=()):
    font = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 25
    )
    captions = json.loads(Path(__file__).with_name("captions.json").read_text())
    with ZipFile(validation_archive()) as source:
        for row in captions:
            sequence = row["sequence"]
            path = folder / f"{sequence}-subtitled.mp4"
            targets, roi = subtitle_clip(
                source, sequence, row["subtitle"], path, font, encoder_args=encoder_args
            )
            yield sequence, path, targets, roi
