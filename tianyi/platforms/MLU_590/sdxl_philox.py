"""Run SDXL LoRAs with the FP16 noise stream used by Euler on A100."""

from functools import partial
from importlib import import_module
from math import prod
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.text_to_image import generate_image, run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def load_pipeline(config):
    prepare_runtime()
    import peft.tuners.lora.model as lora

    from tianyi.models.diffusion_lora import load_lora_pipeline, load_named_adapter

    torch.set_num_threads(4)
    with (
        patch.object(lora, "is_bnb_available", return_value=False),
        patch.object(lora, "is_bnb_4bit_available", return_value=False),
    ):
        load = load_named_adapter if "adapter_name" in config else load_lora_pipeline
        return load(config, device="mlu:0")


def draw_noise(shape, *, generator, device, dtype, layout=None, positive_zero=False):
    noise, offset = normal_noise(
        generator.initial_seed(),
        prod(shape),
        generator.get_offset(),
    )
    if positive_zero:
        # CUDA adds the zero mean in FP32 before rounding the draw to FP16.
        noise += 0.0
    generator.set_offset(offset)
    return torch.from_numpy(noise.astype("float16")).reshape(shape).to(device)


def generate(pipe, prompt, *, positive_zero=False, **sampling):
    draw = partial(draw_noise, positive_zero=positive_zero)
    pipeline = import_module(type(pipe).__module__)
    scheduler = import_module(type(pipe.scheduler).__module__)
    # Older Euler versions also draw noise at each step, even when churn is zero.
    with (
        patch.object(pipeline, "randn_tensor", draw),
        patch.object(scheduler, "randn_tensor", draw),
    ):
        return generate_image(pipe, prompt, **sampling)


def patch_first_draw(pipe):
    pipeline = import_module(type(pipe).__module__)
    randn = pipeline.randn_tensor

    def draw(shape, *, generator, **kwargs):
        # Advance the native generator before replacing the initial latents.
        native = randn(shape, generator=generator, **kwargs)
        noise, _ = normal_noise(generator.initial_seed(), native.numel())
        return (
            torch.from_numpy(noise.astype("float16")).reshape(shape).to(native.device)
        )

    return patch.object(pipeline, "randn_tensor", draw)


def generate_from_first_draw(pipe, prompt, **sampling):
    with patch_first_draw(pipe):
        return generate_image(pipe, prompt, **sampling)


def run(model, description, *, loader=load_pipeline, generate_image_fn=generate):
    config = Path(__file__).resolve().parents[2] / "models" / model / "config.json"
    run_cli(
        loader,
        config,
        description,
        generate=generate_image_fn,
        sampling_overrides={"generator_device": "mlu:0"},
    )
