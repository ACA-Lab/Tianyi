"""Transfer motion with Video-As-Prompt CogVideoX-5B on Ascend 910B."""

import math
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.models.autoencoders import vae
from diffusers.pipelines.cogvideo import pipeline_cogvideox_image2video_mot as mot

from tianyi.models.video_as_prompt import run_cli
from tianyi.models.video_as_prompt_cogvideox_5b import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sfu_noise


@torch.inference_mode()
def generate(pipe, **inputs):
    stream = torch.Generator().manual_seed(torch.initial_seed())
    counter = 0

    def draw(shape, *, generator, device, dtype):
        nonlocal counter
        # The image, video latents and motion reference share one Philox stream.
        noise = sfu_noise(
            shape, generator=stream, device=device, dtype=dtype, counter=counter
        )
        counter += math.ceil(noise.numel() / (4 * 108 * 2048))
        return noise

    with (
        patch.object(vae, "randn_tensor", draw),
        patch.object(mot, "randn_tensor", draw),
    ):
        return pipe(**inputs)


def load_pipeline(checkpoint):
    pipe = infer.load_pipeline(checkpoint, device="npu:0")
    rotary = pipe._prepare_rotary_positional_embeddings

    def position(height, width, num_frames, device, **options):
        cos, sin = rotary(height, width, num_frames, torch.device("cpu"), **options)
        return cos.to(device), sin.to(device)

    pipe._prepare_rotary_positional_embeddings = position
    return partial(generate, pipe)


if __name__ == "__main__":
    use_fp32()
    torch.set_num_threads(4)
    run_cli(
        Path(infer.__file__).with_name("config.json"), load_pipeline, device_type="npu"
    )
