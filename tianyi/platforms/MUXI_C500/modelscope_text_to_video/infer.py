"""Generate ModelScope Text-to-Video clips on MetaX C500."""

import math
from functools import partial
from pathlib import Path

import numpy as np
import torch

from tianyi.models.modelscope_text_to_video import infer
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MUXI_C500._philox import philox_counters
from tianyi.platforms.MUXI_C500.charhelper.clip_sdpa import use_causal_sdpa


def initial_noise(seed, shape, device):
    # A100 draws four normal values per thread and writes one lane at a time.
    threads = 108 * 2048
    count = math.prod(shape)
    blocks = math.ceil(count / (4 * threads))
    words = np.stack([philox_counters(seed, i * 4, threads) for i in range(blocks)])
    pairs = torch.from_numpy(words.astype(np.float32)).to(device).view(-1, 2, threads)
    uniform = pairs[:, 0] * 2**-32 + 2**-33
    angle = pairs[:, 1] * (math.tau * 2**-32) + math.tau * 2**-33
    radius = torch.sqrt(-2 * torch.log(uniform))
    noise = torch.stack((radius * angle.sin(), radius * angle.cos()), dim=1)
    # Match the sampler's zero mean addition, including the sign of zero.
    return (noise.flatten()[:count] + 0.0).view(shape).half()


def prepare_latents(
    prepare,
    batch_size,
    channels,
    frames,
    height,
    width,
    dtype,
    device,
    generator,
    latents,
):
    # Keep the native generator advance. DPM-Solver starts at unit noise scale.
    native = prepare(
        batch_size, channels, frames, height, width, dtype, device, generator, latents
    )
    if latents is not None:
        return native
    return initial_noise(generator.initial_seed(), native.shape, device)


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    use_causal_sdpa(pipe.text_encoder)
    pipe.prepare_latents = partial(prepare_latents, pipe.prepare_latents)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"))
