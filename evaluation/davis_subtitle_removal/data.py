"""Render the synthetic subtitle inputs and return their paired clean DAVIS crops."""

import io
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from evaluation.davis_video_vae.data import validation_archive


def clean_frames(source, sequence):
    targets = []
    for index in range(49):
        member = f"DAVIS/JPEGImages/480p/{sequence}/{index:05d}.jpg"
        with Image.open(io.BytesIO(source.read(member))) as image:
            start = (image.width - 720) // 2
            clean = image.convert("RGB").crop((start, 0, start + 720, 480))
        targets.append(np.asarray(clean))
    return np.stack(targets)


def subtitle_clip(targets, text, path, font, xy):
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
        "-threads:v",
        "15",
        "-x264-params",
        "asm=avx2",
        path,
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for frame in targets:
            overlay = Image.fromarray(frame)
            ImageDraw.Draw(overlay).text(
                xy,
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


def clips(folder, *, input_dir=None):
    font = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 25
    )
    captions = json.loads(Path(__file__).with_name("captions.json").read_text())
    with ZipFile(validation_archive()) as source:
        for row in captions:
            sequence = row["sequence"]
            targets = clean_frames(source, sequence)
            text = row["subtitle"]
            left, top, right, bottom = font.getbbox(text, stroke_width=2)
            x = (720 - (right - left)) // 2 - left
            y = 480 - 18 - bottom
            roi = (x + left - 4, y + top - 4, x + right + 4, y + bottom + 4)
            path = (input_dir or folder) / f"{sequence}-subtitled.mp4"
            if input_dir is None:
                subtitle_clip(targets, text, path, font, (x, y))
            yield sequence, path, targets, roi
