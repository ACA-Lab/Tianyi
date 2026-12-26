"""Generate images with FLUX.1-dev Union Pro 2.0 on MLU590."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.controlnet import configure

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/shakker_flux_union_pro_2/config.json"
)


def generate(components, prompt, *, seed, **sampling):
    from diffusers.models.autoencoders import vae
    from diffusers.pipelines.flux import pipeline_flux_controlnet
    from diffusers.utils.torch_utils import randn_tensor

    from tianyi.models.flux_controlnet import generate_with_condition

    offset = 0

    def draw(shape, **kwargs):
        nonlocal offset
        # The VAE samples first. Diffusion continues from the next Philox counter.
        native = randn_tensor(shape, **kwargs)
        noise, offset = normal_noise(seed, native.numel(), offset)
        return torch.from_numpy(noise).reshape(shape).to(native.dtype).to(native.device)

    with (
        patch.object(vae, "randn_tensor", draw),
        patch.object(pipeline_flux_controlnet, "randn_tensor", draw),
    ):
        return generate_with_condition(
            components, prompt, seed=seed, device="mlu:0", **sampling
        )


def main():
    configure()
    from diffusers.models.transformers import transformer_flux

    from tianyi.models.shakker_flux_union_pro_2.infer import load_components
    from tianyi.platforms.MLU_590.flux_rope import rotary_tables

    transformer_flux.get_1d_rotary_pos_embed = rotary_tables
    load = partial(load_components, offload_device="mlu:0")
    run_cli(load, CONFIG, __doc__, generate=generate)


if __name__ == "__main__":
    main()
