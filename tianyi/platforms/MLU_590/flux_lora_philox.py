"""Run BF16 FLUX LoRAs with a CUDA-style Philox draw for the initial latents."""

import inspect
from functools import partial
from pathlib import Path
from unittest.mock import patch

from tianyi.models.text_to_image import generate_image, run_cli
from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def load_pipeline(config, *, prepare_pipeline=None):
    prepare_runtime()

    import peft.tuners.lora.model as lora_model
    import torch

    from tianyi.models.diffusion_lora import load_lora_pipeline

    torch.set_num_threads(4)
    lora_model.is_bnb_available = lambda: False
    lora_model.is_bnb_4bit_available = lambda: False
    return load_lora_pipeline(config, device="mlu", prepare_pipeline=prepare_pipeline)


def generate(pipe, prompt, *, seed, round_words=True, **sampling):
    import torch

    module = inspect.getmodule(pipe.prepare_latents)
    randn = module.randn_tensor

    def draw(shape, **kwargs):
        # Advance the MLU generator once, as in FluxPipeline.prepare_latents.
        native = randn(shape, **kwargs)
        noise = normal_noise(seed, 0, native.numel(), round_words=round_words)
        return torch.from_numpy(noise).reshape(shape).to(native)

    with patch.object(module, "randn_tensor", draw):
        return generate_image(pipe, prompt, seed=seed, **sampling)


def run(model, description, *, prepare_pipeline=None):
    config = Path(__file__).resolve().parents[2] / "models" / model / "config.json"
    run_cli(
        partial(load_pipeline, prepare_pipeline=prepare_pipeline),
        config,
        description,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )
