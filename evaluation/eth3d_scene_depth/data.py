"""Load the 15 distorted RGB views and raw ETH3D reference depth maps."""

import json
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from mapanything.utils.cropping import crop_resize_if_necessary
from PIL import Image, ImageOps

DATASET = "Uniiii/eth3d_v2"
REVISION = "13889499fb744e11d87ec23a881bedf39ce49051"


def source_file(filename):
    return hf_hub_download(DATASET, filename, revision=REVISION, repo_type="dataset")


def prepare_view(scene, name, rgb_path, depth_path, output):
    with Image.open(rgb_path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
    depth = np.memmap(depth_path, mode="r", dtype="<f4", shape=(rgb.height, rgb.width))
    resized, target = crop_resize_if_necessary(rgb, (518, 336), depthmap=depth)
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
