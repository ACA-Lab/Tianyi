"""Fill a masked text region with the FLUX-Text word-fill adapter."""

import math
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
import yaml
from diffusers import FluxFillPipeline
from huggingface_hub import hf_hub_download, snapshot_download
from peft import LoraConfig
from PIL import Image
from safetensors.torch import load_file
from src.flux.condition import Condition
from src.flux.generate_fill import generate_fill_low_RAM

from tianyi.models.image_to_image import run_cli

ASPECTS = (
    ("2.39:1", 2.39),
    ("2:1", 2),
    ("16:9", 16 / 9),
    ("1.85:1", 1.85),
    ("9:16", 9 / 16),
    ("5:8", 5 / 8),
    ("3:2", 3 / 2),
    ("4:3", 4 / 3),
    ("1:1", 1),
)


def output_size(width, height):
    name, _ = min(ASPECTS, key=lambda item: abs(height / width - 1 / item[1]))
    pixels = min((512**2, 768**2, 1024**2), key=lambda area: abs(area - width * height))
    sizes, transposed = {}, {}
    for key, aspect in ASPECTS:
        w = int(math.sqrt(pixels * aspect) // 16) * 16
        h = int((pixels / w) // 16) * 16
        h, w = min(
            ((h, w), (h - 16, w), (h + 16, w), (h, w - 16), (h, w + 16)),
            key=lambda size: abs(size[0] * size[1] - pixels),
        )
        if (w, h) not in sizes.values():
            sizes[key] = (w, h)
            transposed[":".join(key.split(":")[::-1])] = (h, w)
    return (sizes | transposed)[name]


def load_pipeline(config):
    # Glyph and mask encoding draw from the default VAE stream, twice per edit.
    torch.manual_seed(42)
    base = snapshot_download(
        **config["base"],
        allow_patterns=[
            "model_index.json",
            "scheduler/*",
            "text_encoder*/*",
            "tokenizer*/*",
            "transformer/*",
            "vae/*",
        ],
    )
    adapter = config["adapter"]
    author = yaml.safe_load(
        Path(
            hf_hub_download(**adapter, filename="model_multisize/config.yaml")
        ).read_text()
    )
    pipe = FluxFillPipeline.from_pretrained(base).to(dtype=torch.bfloat16)
    pipe.transformer.gradient_checkpointing = author["train"]["gradient_checkpointing"]
    pipe.transformer.train()
    pipe.transformer.add_adapter(LoraConfig(**author["train"]["lora_config"]))
    pipe.to("cpu", dtype=torch.bfloat16)
    for component in (pipe.text_encoder, pipe.text_encoder_2, pipe.vae):
        component.requires_grad_(False).eval()
    raw = load_file(
        hf_hub_download(
            **adapter, filename="model_multisize/pytorch_lora_weights.safetensors"
        )
    )
    state = {
        key.removeprefix("transformer.")
        .replace("lora_A", "lora_A.default")
        .replace("lora_B", "lora_B.default"): value
        for key, value in raw.items()
    }
    pipe.transformer.load_state_dict(state, strict=False)
    return pipe, author["model"]


@torch.inference_mode()
def edit(pipeline, request, sampling, *, generator_device="cuda"):
    pipe, model_config = pipeline
    with ExitStack() as stack:
        glyph, mask, image = [
            stack.enter_context(Image.open(path)) for path in request["image"]
        ]
        width, height = size = output_size(*image.size)
        condition = Condition(
            condition_type="word_fill",
            condition=[
                (255 - np.asarray(glyph.resize(size).convert("RGB"))) / 255,
                np.asarray(mask.resize(size).convert("RGB")) / 255,
                image.resize(size),
            ],
            position_delta=[0, 0],
        )
    output = generate_fill_low_RAM(
        pipe,
        prompt=request.get("model_prompt", request["prompt"]),
        conditions=[condition],
        height=height,
        width=width,
        generator=torch.Generator(device=generator_device).manual_seed(request["seed"]),
        model_config=model_config,
        default_lora=True,
        **sampling,
    ).images[0]
    destination = Path(request["output"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    output.save(destination)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        edit,
        Path(__file__).with_name("config.json"),
        __doc__,
        image_count=3,
    )
