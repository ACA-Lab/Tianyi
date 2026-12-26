"""Edit a source image with a FLUX.1 Kontext adapter on the frozen BF16 base."""

import json
from pathlib import Path

import torch
from PIL import Image, ImageOps

from tianyi.models.modelscope_files import download_files


def load_base():
    from diffusers import FluxKontextPipeline

    base = json.loads(Path(__file__).with_name("base.json").read_text())
    return FluxKontextPipeline.from_pretrained(
        download_files(**base), torch_dtype=torch.bfloat16, local_files_only=True
    )


def apply_lora(pipe, lora):
    pipe.load_lora_weights(
        lora["repo_id"],
        revision=lora["revision"],
        weight_name=lora["weight_name"],
        adapter_name=lora.get("adapter_name"),
    )
    if "weight" in lora:
        pipe.set_adapters([lora["adapter_name"]], adapter_weights=[lora["weight"]])


def load_pipeline(config):
    pipe = load_base()
    pipe.enable_model_cpu_offload()
    apply_lora(pipe, config["lora"])
    return pipe, config["prompt_prefix"]


def load_then_offload(config):
    pipe = load_base()
    apply_lora(pipe, config["lora"])
    pipe.enable_model_cpu_offload()
    return pipe, config["prompt_prefix"]


def fit_image(image, size):
    return ImageOps.fit(image, size, method=Image.Resampling.LANCZOS)


@torch.inference_mode()
def edit(
    model, request, sampling, *, prepare_image=fit_image, generator_device="cuda:0"
):
    pipe, prefix = model
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
        if prepare_image is not None:
            image = prepare_image(image, (sampling["width"], sampling["height"]))
    prompt = f"{prefix} {request['prompt']}" if prefix else request["prompt"]
    generator = torch.Generator(generator_device).manual_seed(request["seed"])
    result = pipe(prompt=prompt, image=image, generator=generator, **sampling).images[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    result.save(output)
