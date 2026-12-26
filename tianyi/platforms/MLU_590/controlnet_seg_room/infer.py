"""Edit an image with the room segmentation ControlNet on MLU590."""

from functools import partial
from itertools import count
from math import prod
from pathlib import Path
from unittest.mock import patch

import torch
from torch.linalg import solve

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def solve_coefficients(matrix, rhs):
    return solve(matrix.cpu(), rhs.cpu()).to(rhs.device)


def load_pipeline(config):
    from room_unipc import UniPCMultistepScheduler

    from tianyi.models.controlnet_seg_room import infer

    class RoomScheduler(UniPCMultistepScheduler):
        # UniPC 0.15 indexes CPU coefficient tables with the current timestep.
        def set_timesteps(self, num_inference_steps, device=None):
            super().set_timesteps(num_inference_steps, device="cpu")
            self.cpu_timesteps = self.timesteps
            self.timesteps = self.cpu_timesteps.to(device)

        def step(self, model_output, timestep, sample, return_dict=True):
            with (
                patch.object(self, "timesteps", self.cpu_timesteps),
                patch.object(torch.linalg, "solve", solve_coefficients),
            ):
                return super().step(
                    model_output, timestep.cpu(), sample, return_dict=return_dict
                )

    return infer.load_pipeline(config, device="mlu:0", scheduler=RoomScheduler)


def draw(counter, shape, *, generator, device, dtype, **kwargs):
    if isinstance(generator, list):
        (generator,) = generator
    values = normal_noise(
        generator.initial_seed(), next(counter), prod(shape), round_words=True
    )
    return torch.from_numpy(values).reshape(shape).to(dtype=dtype).to(device)


def edit(pipe, request, sampling):
    import stable_diffusion_controlnet_inpaint_img2img as room
    from diffusers.models.autoencoders import vae

    from tianyi.models.controlnet_seg_room import infer

    # Both VAE posteriors and the intervening diffusion draw share one stream.
    noise = partial(draw, count())
    with (
        patch.object(vae, "randn_tensor", noise),
        patch.object(room, "randn_tensor", noise),
    ):
        infer.edit(pipe, request, sampling, generator_device="mlu:0")


if __name__ == "__main__":
    prepare_runtime()
    config = (
        Path(__file__).resolve().parents[3] / "models/controlnet_seg_room/config.json"
    )
    run_cli(load_pipeline, edit, config, __doc__)
