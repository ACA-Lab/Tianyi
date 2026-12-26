"""Generate images with the Shakker Labs FLUX depth ControlNet on MLU590."""

from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.controlnet import configure

from .precision import attention, install

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/shakker_flux_controlnet_depth/config.json"
)


def load_components(config):
    from evaluation.geneval.prepare_midas import cached_depth
    from tianyi.models.flux_controlnet import load_controlnet, load_flux

    torch.set_num_threads(4)
    control = load_controlnet(config["controlnet"])
    pipe = load_flux(control).to("mlu:0")
    install(pipe)
    return pipe, cached_depth(config["depth_estimator"])


def generate(components, request, sampling):
    from diffusers.models.autoencoders import vae
    from diffusers.models.transformers import transformer_flux
    from diffusers.pipelines.flux import pipeline_flux_controlnet
    from diffusers.utils.torch_utils import randn_tensor

    from tianyi.models.flux_depth_controlnet import generate as generate_depth
    from tianyi.platforms.MLU_590.flux_rope import rotary_tables

    offset = 0

    def draw(shape, **kwargs):
        nonlocal offset
        # The VAE posterior and diffusion noise share a Philox counter.
        native = randn_tensor(shape, **kwargs)
        noise, offset = normal_noise(request["seed"], native.numel(), offset)
        return torch.from_numpy(noise).reshape(shape).to(native.dtype).to(native.device)

    with (
        patch.object(transformer_flux, "get_1d_rotary_pos_embed", rotary_tables),
        patch.object(transformer_flux, "dispatch_attention_fn", attention),
        patch.object(vae, "randn_tensor", draw),
        patch.object(pipeline_flux_controlnet, "randn_tensor", draw),
    ):
        generate_depth(components, request, sampling, device="mlu:0")


if __name__ == "__main__":
    configure()
    run_cli(load_components, generate, CONFIG, __doc__)
