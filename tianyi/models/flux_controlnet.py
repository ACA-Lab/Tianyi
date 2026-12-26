"""Load the shared BF16 FLUX.1-dev base with a ControlNet."""

import json
from pathlib import Path

import torch
from diffusers import FluxControlNetModel, FluxControlNetPipeline

from tianyi.models.modelscope_files import download_files


def load_controlnet(source):
    return FluxControlNetModel.from_pretrained(
        source["repo_id"],
        revision=source["revision"],
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
    )


def load_pipeline(controlnet, *, offload="model", device=None):
    bases = json.loads(Path(__file__).with_name("lora_bases.json").read_text())
    base = download_files(**bases["flux_1_dev"]["checkpoint"])
    pipe = FluxControlNetPipeline.from_pretrained(
        base, controlnet=controlnet, torch_dtype=torch.bfloat16, local_files_only=True
    )
    if device is not None:
        return pipe.to(device)
    if offload == "sequential":
        pipe.enable_sequential_cpu_offload()
    else:
        pipe.enable_model_cpu_offload()
    return pipe


@torch.inference_mode()
def generate_with_condition(
    components, prompt, *, seed, generator_device="cuda:0", **sampling
):
    pipe, condition = components
    image = pipe(
        prompt=prompt,
        control_image=condition,
        generator=torch.Generator(generator_device).manual_seed(seed),
        **sampling,
    ).images[0]
    return image.convert("RGB")
