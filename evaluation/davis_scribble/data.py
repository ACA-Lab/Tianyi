"""The first 16 frames and three foreground outlines per DAVIS validation sequence."""

import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from evaluation.davis_video_vae.data import validation_archive

KEYFRAMES = (0, 8, 15)
SIZE = (512, 288)


def contour(mask):
    foreground = (
        np.asarray(mask.convert("L").resize(SIZE, Image.Resampling.NEAREST)) > 0
    )
    edge = np.zeros_like(foreground)
    vertical = foreground[1:] != foreground[:-1]
    horizontal = foreground[:, 1:] != foreground[:, :-1]
    edge[1:] |= vertical
    edge[:-1] |= vertical
    edge[:, 1:] |= horizontal
    edge[:, :-1] |= horizontal
    thick = edge.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            thick |= np.roll(edge, (dy, dx), axis=(0, 1))
    return Image.fromarray(thick.astype(np.uint8) * 255).convert("RGB")


def cases():
    captions = json.loads(Path(__file__).with_name("captions.json").read_text())
    with ZipFile(validation_archive()) as archive:
        names = archive.read("DAVIS/ImageSets/2017/val.txt").decode().split()
        for sequence in names[:15]:
            refs, scribbles = [], []
            for i in range(16):
                stem = f"480p/{sequence}/{i:05d}"
                with Image.open(
                    io.BytesIO(archive.read(f"DAVIS/JPEGImages/{stem}.jpg"))
                ) as rgb:
                    refs.append(
                        np.asarray(
                            rgb.convert("RGB").resize(SIZE, Image.Resampling.LANCZOS)
                        )
                    )
                if i in KEYFRAMES:
                    with Image.open(
                        io.BytesIO(archive.read(f"DAVIS/Annotations/{stem}.png"))
                    ) as mask:
                        scribbles.append(contour(mask))
            yield sequence, captions[sequence], refs, scribbles
