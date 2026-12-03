"""Load the 15 distorted RGB views and raw ETH3D reference depth maps."""

import json
from pathlib import Path

import cv2
import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps

DATASET = "Uniiii/eth3d_v2"
REVISION = "13889499fb744e11d87ec23a881bedf39ce49051"


def source_file(filename):
    return hf_hub_download(DATASET, filename, revision=REVISION, repo_type="dataset")


def prepare_view(scene, name, rgb_path, depth_path, output):
    with Image.open(rgb_path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
    depth = np.memmap(depth_path, mode="r", dtype="<f4", shape=(rgb.height, rgb.width))
    width, height = 518, 336
    scale = max(width / rgb.width, height / rgb.height) + 1e-8
    size = (int(rgb.width * scale), int(rgb.height * scale))
    top, left = (size[1] - height) // 2, (size[0] - width) // 2
    resized = rgb.resize(size, Image.Resampling.LANCZOS).crop(
        (left, top, left + width, top + height)
    )
    target = cv2.resize(depth, size, interpolation=cv2.INTER_NEAREST)[
        top : top + height, left : left + width
    ]
    directory = output / scene
    directory.mkdir(parents=True, exist_ok=True)
    filename = directory / (Path(name).stem + ".png")
    resized.save(filename)
    return filename, np.asarray(target, dtype=np.float32)


def scenes(output):
    frames = json.loads(Path(__file__).with_name("frames.json").read_text())
    for scene, names in frames.items():
        views = []
        for name in names:
            image = source_file(f"{scene}/distorded_images/images/{name}")
            depth = source_file(f"{scene}/depths/{name}")
            views.append(prepare_view(scene, name, image, depth, output))
        yield scene, views
