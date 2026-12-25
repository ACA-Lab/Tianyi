"""Generate seamless textures with Pattern Diffusion on MetaX C500."""

from pathlib import Path

import torch
from diffusers import DDPMScheduler
from torch.nn.attention import SDPBackend, sdpa_kernel

from tianyi.models.stable_diffusion import load_pipeline
from tianyi.models.text_to_image import generate_image, run_cli


def load_pattern(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pipe = load_pipeline(config)
    pipe.text_encoder.set_attn_implementation("eager")
    pipe.unet.forward = sdpa_kernel(SDPBackend.MATH)(pipe.unet.forward)
    pipe.scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
    return pipe


def set_padding(pipe, mode):
    for model in (pipe.unet, pipe.vae):
        for layer in model.modules():
            if isinstance(layer, torch.nn.Conv2d):
                layer.padding_mode = mode


def tile_step(pipe, step, timestep, tensors):
    # The author's callback switches padding after the first 80% of the steps.
    boundary = int(pipe.num_timesteps * 0.8)
    if step < boundary:
        tensors["latents"] = torch.roll(tensors["latents"], (64, 64), (2, 3))
    elif step == boundary:
        set_padding(pipe, "circular")
    return tensors


def generate(pipe, prompt, **sampling):
    set_padding(pipe, "zeros")
    return generate_image(pipe, prompt, callback_on_step_end=tile_step, **sampling)


if __name__ == "__main__":
    run_cli(
        load_pattern,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
