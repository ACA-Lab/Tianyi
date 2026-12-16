"""Run FLUX.1-dev LoRAs with the BF16 rounding used by PyTorch 2.6."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.text_to_image import generate_image, run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.flux_lora_philox import load_pipeline


def rms_norm(module, eps, x):
    # PyTorch 2.6 rounds epsilon and the input to the affine transform to BF16.
    values = x.float()
    scale = torch.rsqrt(values.pow(2).mean(-1, keepdim=True).add_(eps))
    return (values * scale).type_as(x) * module.weight


def load_flux(config):
    pipe = load_pipeline(config)
    for module in pipe.transformer.modules():
        if isinstance(module, torch.nn.RMSNorm):
            eps = float(torch.tensor(module.eps, dtype=torch.bfloat16, device="cpu"))
            module.forward = partial(rms_norm, module, eps)
    return pipe


def generate(pipe, prompt, *, seed, **sampling):
    from diffusers.pipelines.flux import pipeline_flux

    randn = pipeline_flux.randn_tensor

    def draw(shape, **kwargs):
        native = randn(shape, **kwargs)
        noise, _ = normal_noise(seed, native.numel())
        return torch.from_numpy(noise).reshape(shape).bfloat16().to(native.device)

    with patch.object(pipeline_flux, "randn_tensor", draw):
        return generate_image(pipe, prompt, seed=seed, **sampling)


def run(model, description, loader=load_flux):
    config = Path(__file__).resolve().parents[2] / "models" / model / "config.json"
    run_cli(
        loader,
        config,
        description,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )
