"""Generate images with FLUX.1 on Ascend 910B."""

import json
import math
from contextlib import ExitStack
from pathlib import Path

import torch
from diffusers import FluxPipeline
from huggingface_hub import hf_hub_download

from tianyi.models import flux_lora_fp16
from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_noise, start_generator
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import normal_noise

MODELS = Path(__file__).resolve().parents[2] / "models"


def load_pipeline(config):
    if config.get("upcast_vae"):
        return flux_lora_fp16.load_pipeline(config, device="npu:0")

    base = config["base"]
    if isinstance(base, str):
        base = json.loads((MODELS / "lora_bases.json").read_text())[base]["checkpoint"]
    weights = download_files(**base)
    pipe = FluxPipeline.from_pretrained(
        weights, torch_dtype=torch.bfloat16, local_files_only=True
    )
    adapter = Path(hf_hub_download(**config["lora"]))
    pipe.load_lora_weights(str(adapter.parent), weight_name=adapter.name)
    if "lora_scale" in config:
        pipe.fuse_lora(lora_scale=config["lora_scale"])
    return pipe.to("npu:0")


def main(name, loader=load_pipeline, *, format_prompt=None):
    use_fp32()
    worker = None

    @torch.inference_mode()
    def generate(
        pipe,
        prompt,
        *,
        seed,
        generator_device,
        height=1024,
        width=1024,
        prompt_suffix="",
        **sampling,
    ):
        nonlocal worker
        if format_prompt is not None:
            prompt = format_prompt(prompt)
        shape = (1, 16, height // 8, width // 8)
        if generator_device == "cpu":
            if worker is None:
                worker = stack.enter_context(start_generator())
            noise = cpu_noise(worker, seed, shape, pipe.transformer.dtype)
        else:
            values = normal_noise(seed, math.prod(shape))
            noise = torch.from_numpy(values).reshape(shape).to(torch.bfloat16)
        # Diffusers expects the 2 × 2 patches to be packed for supplied latents.
        latents = pipe._pack_latents(noise, *shape)
        return pipe(
            prompt=prompt + prompt_suffix,
            latents=latents,
            height=height,
            width=width,
            **sampling,
        ).images[0]

    with ExitStack() as stack:
        run_cli(loader, MODELS / name / "config.json", __doc__, generate=generate)
