"""Generate anime illustrations with Archfey Anime on MLU590."""

import inspect
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tianyi.models.text_to_image import generate_image, run_cli
from tianyi.platforms.MLU_590.cuda_numpy_noise import philox_pair

CONFIG = Path(__file__).resolve().parents[3] / "models/archfey_anime/config.json"


def load_pipeline(config):
    import peft.tuners.lora.model as lora_model
    import torch_mlu  # noqa: F401

    from tianyi.models.diffusion_lora import load_named_adapter

    lora_model.is_bnb_available = lambda: False
    lora_model.is_bnb_4bit_available = lambda: False
    return load_named_adapter(config, device="mlu:0")


def generate(pipe, prompt, *, seed, **sampling):
    import torch

    module = inspect.getmodule(pipe.prepare_latents)
    randn = module.randn_tensor

    def draw(shape, **kwargs):
        native = randn(shape, **kwargs)
        x, y = philox_pair(seed, 0, native.numel())
        scale = np.float32(2**-32)
        turn = np.float32(2 * np.pi * 2**-32)
        # Round each product to FP32 before adding the half-step.
        radius = np.sqrt(-2 * np.log(x.astype(np.float32) * scale + scale / 2))
        angle = y.astype(np.float32) * turn + turn / 2
        noise = (radius * np.sin(angle)).astype(np.float16)
        return torch.from_numpy(noise).reshape(shape).to(native.device)

    with patch.object(module, "randn_tensor", draw):
        return generate_image(pipe, prompt, seed=seed, **sampling)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )
