"""Run a published SD 1.5 Diffusers pipeline on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli


def run(model, description, *, generator_device):
    for module in ("transformer_engine", "xformers", "mistral_common", "deepspeed"):
        sys.modules[module] = None

    import torch
    import torch_mlu  # noqa: F401

    from tianyi.models.stable_diffusion import load_pipeline

    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    config = Path(__file__).resolve().parents[2] / "models" / model / "config.json"
    run_cli(
        partial(load_pipeline, device="mlu:0"),
        config,
        description,
        sampling_overrides={"generator_device": generator_device},
    )


def prepare_runtime():
    for module in ("deepspeed", "xformers", "transformer_engine"):
        sys.modules[module] = None

    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()


def load_pretrained(config, *, upcast_vae=False):
    prepare_runtime()
    from tianyi.models.stable_diffusion import load_pipeline as load_sd

    return load_sd(config, device="mlu:0", upcast_vae=upcast_vae)


def generate_from_noise(pipe, prompt, *, seed, generator_device, **sampling):
    import torch

    from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise

    size = pipe.vae_scale_factor
    shape = (1, 4, sampling["height"] // size, sampling["width"] // size)
    # PNDM, UniPC and DDIM with eta=0 only need the initial noise.
    count = 4 * shape[2] * shape[3]
    noise = normal_noise(seed % 2**64, 0, count, round_words=True)
    latents = torch.from_numpy(noise.astype("float16").reshape(shape))
    with torch.inference_mode():
        return pipe(
            prompt=prompt, latents=latents.to(generator_device), **sampling
        ).images[0]


def load_with_centered_group_norm(config, *, upcast_vae=False):
    from tianyi.platforms.MLU_590.group_norm import use_centered_group_norm

    pipe = load_pretrained(config, upcast_vae=upcast_vae)
    use_centered_group_norm(pipe.unet)
    use_centered_group_norm(pipe.vae)
    return pipe


def load_with_fp32_group_norm(config):
    from tianyi.platforms.MLU_590.group_norm import use_fp32_group_norm

    pipe = load_pretrained(config)
    use_fp32_group_norm(pipe.unet)
    use_fp32_group_norm(pipe.vae)
    return pipe


def load_sd15_vae(config):
    prepare_runtime()
    from tianyi.models.sd15_vae import load_pipeline

    return load_pipeline(config, device="mlu:0")


def load_ddim_checkpoint(config):
    prepare_runtime()
    from diffusers import DDIMScheduler

    from tianyi.models.stable_diffusion import load_embedded_single_file

    return load_embedded_single_file(
        config, scheduler_class=DDIMScheduler, upcast_vae=False, device="mlu:0"
    )


def load_with_fp16_bias(config):
    return apply_fp16_bias(load_pretrained(config))


def apply_fp16_bias(pipe):
    from types import MethodType

    import torch

    from tianyi.platforms.MLU_590.sd_fp16 import convolution

    # A100 rounds the FP16 convolution output before adding the channel bias.
    for component in (pipe.unet, pipe.vae):
        for layer in component.modules():
            if isinstance(layer, torch.nn.Conv2d) and layer.bias is not None:
                layer.forward = MethodType(convolution, layer)
    return pipe


def generate_with_a100_latents(pipe, prompt, *, seed, generator_device, **sampling):
    import torch

    from tianyi.platforms.MLU_590.a100_noise import draw_fp16_latents, initial_noise

    scale = pipe.vae_scale_factor
    shape = (
        1,
        pipe.unet.config.in_channels,
        sampling["height"] // scale,
        sampling["width"] // scale,
    )
    generator = torch.Generator(device=generator_device).manual_seed(seed)
    draw = initial_noise if pipe.unet.dtype == torch.float32 else draw_fp16_latents
    latents = draw(
        shape, generator=generator, device=generator_device, dtype=pipe.unet.dtype
    )
    with torch.inference_mode():
        return pipe(
            prompt=prompt, generator=generator, latents=latents, **sampling
        ).images[0]
