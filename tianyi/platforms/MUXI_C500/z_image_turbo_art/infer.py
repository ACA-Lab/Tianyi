"""Generate images with Z-Image-Turbo-Art on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.models.z_image_turbo_art import infer
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    prepare = pipe.prepare_latents

    def prepare_latents(
        batch_size,
        num_channels_latents,
        height,
        width,
        dtype,
        device,
        generator,
        latents=None,
    ):
        # Let Diffusers advance the device generator before copying the A100 draw.
        result = prepare(
            batch_size,
            num_channels_latents,
            height,
            width,
            dtype,
            device,
            generator,
            latents,
        )
        values = normal(generator.initial_seed(), result.numel(), positive_zero=True)
        return result.copy_(torch.from_numpy(values).view_as(result))

    pipe.prepare_latents = prepare_latents
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
