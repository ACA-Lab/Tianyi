"""Run the validated CogVideoX Disney LoRA sampler on MLU590."""

import sys

import torch

from tianyi.models.video_diffusion import load_cogvideox, run_cli
from tianyi.platforms.MLU_590.cuda_initial_noise import initial_noise
from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config):
    pipe = load_cogvideox(config)
    prepare = pipe.prepare_latents

    def prepare_latents(
        batch_size,
        num_channels_latents,
        num_frames,
        height,
        width,
        dtype,
        device,
        generator,
        latents=None,
    ):
        if latents is None:
            shape = (
                batch_size,
                (num_frames - 1) // pipe.vae_scale_factor_temporal + 1,
                num_channels_latents,
                height // pipe.vae_scale_factor_spatial,
                width // pipe.vae_scale_factor_spatial,
            )
            latents = initial_noise(
                generator.initial_seed(), shape, device, dtype=dtype
            )
            generator.set_offset(4)
        return prepare(
            batch_size,
            num_channels_latents,
            num_frames,
            height,
            width,
            dtype,
            device,
            generator,
            latents,
        )

    pipe.prepare_latents = prepare_latents
    return pipe


def run(config):
    sys.modules.update(apex=None, bitsandbytes=None, deepspeed=None)
    from diffusers.utils import import_utils

    import_utils._flash_attn_available = False
    import_utils._flash_attn_3_available = False
    import_utils._xformers_available = False
    set_precision()
    torch.set_num_threads(4)
    run_cli(load_pipeline, config, offload_device="mlu:0", generator_device="mlu:0")
