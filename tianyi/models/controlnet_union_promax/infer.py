"""Generate four SDXL images from a prompt and a relative-depth map."""

import json
import random
from pathlib import Path

import numpy as np
import torch
from diffusers import ControlNetUnionModel, StableDiffusionXLControlNetUnionPipeline
from PIL import Image

from tianyi.models.image_to_image import read_requests
from tianyi.models.modelscope_files import download_files

MODEL = Path(__file__).resolve().parent


def load_pipeline(config, *, device=None):
    bases = json.loads((MODEL.parent / "lora_bases.json").read_text())
    base = download_files(**bases["sdxl_base_1_0"]["checkpoint"])
    controlnet = ControlNetUnionModel.from_pretrained(
        **config["controlnet"], torch_dtype=torch.float16, use_safetensors=True
    )
    pipeline = StableDiffusionXLControlNetUnionPipeline.from_pretrained(
        base, controlnet=controlnet, torch_dtype=torch.float16
    )
    if device is not None:
        return pipeline.to(device)
    pipeline.enable_model_cpu_offload(gpu_id=0)
    return pipeline


@torch.inference_mode()
def generate(pipeline, requests, config, *, latents=None):
    sampling = config["sampling"]
    size = (sampling["width"], sampling["height"])
    batch = config["batch_size"]
    for request in requests:
        with Image.open(request["image"]) as image:
            guide = image.convert("RGB").resize(size, Image.Resampling.NEAREST)
        outputs = pipeline(
            prompt=[request["prompt"]] * batch,
            control_image=guide,
            negative_prompt=[config["negative_prompt"]] * batch,
            control_mode=[1],
            latents=next(latents) if latents is not None else None,
            **sampling,
        ).images
        destination = Path(request["output"])
        destination.mkdir(parents=True, exist_ok=True)
        for group, image in enumerate(outputs):
            image.save(destination / f"{group}.png")


def main(*, device=None, run=generate):
    requests = read_requests(__doc__)
    config = json.loads((MODEL / "config.json").read_text())
    # ControlNet++ advances one RNG stream across validation rows in order.
    seed = requests[0]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    run(load_pipeline(config, device=device), requests, config)


if __name__ == "__main__":
    main()
