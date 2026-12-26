"""Edit an image with UniVA on three MLU590 cards."""

import math
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision


def draw_latents(shape, *, generator, device, dtype):
    noise, _ = normal_noise(
        generator.initial_seed(), math.prod(shape), positive_radius=True
    )
    return torch.from_numpy(noise).reshape(shape).to(dtype).to(device)


def place_rotary(embedding):
    forward = embedding.forward

    def rotary(ids):
        # FLUX builds the angles in FP64 and returns FP32 sine and cosine.
        cos, sin = forward(ids.cpu())
        return cos.to(ids.device), sin.to(ids.device)

    embedding.forward = rotary


def main():
    set_precision()
    torch.mlu.manual_seed_all(42)
    torch.backends.cnnl.deterministic = True
    torch.backends.cnnl.benchmark = False

    from tianyi.models.gpt_image_edit import infer

    devices = tuple(map(torch.device, ("mlu:0", "mlu:1", "mlu:2")))
    with TemporaryDirectory(prefix="univa-") as work:

        def load(config):
            components = infer.load_pipeline(config, Path(work), devices=devices)
            from univa.utils import flux_pipeline

            flux_pipeline.randn_tensor = draw_latents
            pipe = components[2]
            place_rotary(pipe.transformer.pos_embed)
            return components

        edit = partial(infer.edit, devices=devices)
        run_cli(load, edit, infer.ROOT / "config.json", __doc__)


if __name__ == "__main__":
    main()
