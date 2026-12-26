"""Generate seamless textures with Pattern Diffusion."""

from functools import partial
from pathlib import Path

import torch
from diffusers import DDPMScheduler

from tianyi.models.stable_diffusion import load_pipeline
from tianyi.models.text_to_image import generate_image, run_cli


def load_pattern(config, *, device):
    pipe = load_pipeline(config, device=device)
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


def main(device="cuda:0"):
    run_cli(
        partial(load_pattern, device=device),
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )


if __name__ == "__main__":
    run_cli(
        load_pattern,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
