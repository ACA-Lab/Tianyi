"""Prepare the reference-depth input using the author's CPU detector."""

from pathlib import Path

import numpy as np
import torch
from custom_controlnet_aux.depth_anything_v2 import (
    DepthAnythingV2,
    DepthAnythingV2Detector,
    model_configs,
)
from huggingface_hub import hf_hub_download
from PIL import Image

from tianyi.models.image_to_image import run_cli


def load_detector(config):
    checkpoint = config["depth_checkpoint"]
    filename = checkpoint["filename"]
    model = DepthAnythingV2(**model_configs[filename])
    model.load_state_dict(
        torch.load(hf_hub_download(**checkpoint), map_location="cpu", weights_only=True)
    )
    return DepthAnythingV2Detector(model.eval(), filename).to("cpu")


def prepare(detector, request, sampling):
    with Image.open(request["image"]) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.float32)
    tensor = torch.from_numpy(array / 255.0).unsqueeze(0)
    pixels = (tensor[0].numpy() * 255.0).astype(np.uint8)
    depth = detector(pixels, detect_resolution=512, max_depth=1, output_type="np")
    # The archived RefControl inputs encode nonzero depth pixels as a binary mask.
    depth = Image.fromarray((depth != 0).astype(np.uint8) * 255)
    target = Path(request["output"])
    path = target.parent / "depth" / (target.name + ".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    depth.save(path)


if __name__ == "__main__":
    run_cli(load_detector, prepare, Path(__file__).with_name("config.json"), __doc__)
