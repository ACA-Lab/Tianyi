"""Generate images conditioned on an XLabs IP-Adapter reference photograph."""

from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image

from tianyi.models.xlabs_controlnet.model import load_base


def load_pipeline(config, *, device="cuda"):
    pipe = load_base(device=device)
    pipe.image_encoder_path = snapshot_download(
        **config["vision_encoder"],
        allow_patterns=["model.safetensors", "config.json", "preprocessor_config.json"],
    )
    pipe.set_ip(
        local_path=hf_hub_download(**config["ip_adapter"]),
        num_tokens=config["projection_tokens"],
    )
    return pipe


@torch.inference_mode()
def generate(pipe, request, sampling):
    with Image.open(request["image"]) as reference:
        image = pipe(
            request["prompt"],
            image_prompt=reference.convert("RGB"),
            seed=request["seed"],
            **sampling,
        )
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)
