"""Run Gf_style with its external MSE decoder."""

from pathlib import Path

import torch
from diffusers import AutoencoderKL, DDIMScheduler

from tianyi.models.stable_diffusion import load_single_file
from tianyi.models.text_to_image import run_cli


class Float32Decoder(AutoencoderKL):
    def decode(self, z, *args, **kwargs):
        return super().decode(z.float(), *args, **kwargs)


def load_pipeline(config):
    # The original run rounded the decoder weights to FP16 before promoting them.
    vae = Float32Decoder.from_pretrained(
        **config["vae"], use_safetensors=True, torch_dtype=torch.float16
    )
    pipe = load_single_file(config, scheduler_class=DDIMScheduler, vae=vae)
    pipe.vae.float()
    pipe.vae.register_to_config(force_upcast=False)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
