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


def load_flux(config, *, prepare_pipeline=None):
    pipe = load_pipeline(config, prepare_pipeline=prepare_pipeline)
    for module in pipe.transformer.modules():
        if isinstance(module, torch.nn.RMSNorm):
            eps = float(torch.tensor(module.eps, dtype=torch.bfloat16, device="cpu"))
            module.forward = partial(rms_norm, module, eps)
    return pipe


def load_with_cpu_rope(config, *, prepare_pipeline=None, loader=load_flux):
    pipe = loader(config, prepare_pipeline=prepare_pipeline)
    return use_cpu_rope(pipe)


def use_cpu_rope(pipe):
    positions = pipe.transformer.pos_embed.forward

    def cpu_positions(ids):
        # The Diffusers FLUX embedding computes frequencies in FP64.
        return tuple(table.to(ids.device) for table in positions(ids.cpu()))

    pipe.transformer.pos_embed.forward = cpu_positions
    return pipe


def generate(pipe, prompt, *, seed, positive_radius=False, **sampling):
    from diffusers.pipelines.flux import pipeline_flux

    randn = pipeline_flux.randn_tensor

    def draw(shape, **kwargs):
        native = randn(shape, **kwargs)
        noise, _ = normal_noise(seed, native.numel(), positive_radius=positive_radius)
        return torch.from_numpy(noise).reshape(shape).bfloat16().to(native.device)

    with patch.object(pipeline_flux, "randn_tensor", draw):
        return generate_image(pipe, prompt, seed=seed, **sampling)


def run(model, description, loader=load_flux, *, positive_radius=False):
    config = Path(__file__).resolve().parents[2] / "models" / model / "config.json"
    run_cli(
        loader,
        config,
        description,
        generate=partial(generate, positive_radius=positive_radius),
        sampling_overrides={"generator_device": "mlu:0"},
    )
