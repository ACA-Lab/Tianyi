"""Generate images with KREA's aesthetic ControlNet and its fixed Canny condition."""

from functools import partial
from pathlib import Path

import cv2
import numpy as np
import torch
from diffusers import EulerAncestralDiscreteScheduler, StableDiffusionControlNetPipeline
from huggingface_hub import snapshot_download
from PIL import Image

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda:0"):
    torch.set_num_threads(4)
    snapshot = Path(
        snapshot_download(
            **config["checkpoint"], allow_patterns=config["component_files"]
        )
    )
    sampling = config["sampling"]
    size = (sampling["width"], sampling["height"])
    with Image.open(snapshot / config["control_image"]) as source:
        image = source.convert("RGB").resize(size, Image.Resampling.LANCZOS)
    thresholds = config["canny_thresholds"]
    edges = cv2.Canny(np.asarray(image), *thresholds)
    condition = Image.fromarray(np.repeat(edges[:, :, None], 3, axis=2))
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        snapshot,
        torch_dtype=torch.float16,
        local_files_only=True,
        use_safetensors=False,
    ).to(device)
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    return partial(pipe, image=condition)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
