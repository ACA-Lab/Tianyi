"""Transfer illustration style between two images with FLUX.2 Klein 4B."""

from pathlib import Path

import torch
from diffusers import Flux2KleinPipeline
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli

CONFIG = Path(__file__).with_name("config.json")


def load_pipeline(config, *, device="cuda:0", load_adapter=None):
    torch.set_num_threads(4)
    base = snapshot_download(
        **config["base"],
        allow_patterns=[
            "model_index.json",
            "scheduler/*",
            "text_encoder/*",
            "tokenizer/*",
            "transformer/*",
            "vae/*",
        ],
    )
    pipe = Flux2KleinPipeline.from_pretrained(
        base, torch_dtype=torch.bfloat16, local_files_only=True
    )
    adapter = Path(hf_hub_download(**config["adapter"]))
    if load_adapter is None:
        pipe.load_lora_weights(str(adapter), weight_name=adapter.name)
    else:
        load_adapter(pipe, adapter)
    return pipe.to(device)


def resize_pair(paths):
    with Image.open(paths[0]) as content, Image.open(paths[1]) as style:
        width, height = content.size
        scale = 768 / max(width, height)
        size = tuple(max(64, round(side * scale / 64) * 64) for side in (width, height))
        images = [
            image.convert("RGB").resize(size, Image.Resampling.LANCZOS)
            for image in (content, style)
        ]
    return images, size


def edit(pipe, request, sampling):
    images, (width, height) = resize_pair(request["image"])
    options = {**sampling, "height": height, "width": width}
    sample_image(pipe, request, options, images, generator_device="cpu")


if __name__ == "__main__":
    run_cli(load_pipeline, edit, CONFIG, __doc__, image_count=2)
