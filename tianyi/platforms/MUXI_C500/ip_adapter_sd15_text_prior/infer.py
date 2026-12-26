"""Generate with the Kandinsky text prior and SD1.5 IP-Adapter on MetaX C500."""

from functools import partial
from pathlib import Path

import torch

from tianyi.platforms.MUXI_C500._philox import fp16_normal


def configure_latents(pipe):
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
        if latents is not None:
            return prepare(
                batch_size,
                num_channels_latents,
                height,
                width,
                dtype,
                device,
                generator,
                latents,
            )
        offset = generator.get_offset()
        native = prepare(
            batch_size, num_channels_latents, height, width, dtype, device, generator
        )
        # Keep the native generator advance and reproduce the A100 initial draw.
        noise = fp16_normal(generator.initial_seed(), offset, native.shape)
        return torch.from_numpy(noise).to(native) * pipe.scheduler.init_noise_sigma

    pipe.prepare_latents = prepare_latents


def main():
    from diffusers.utils import import_utils

    import_utils._flash_attn_available = False
    from tianyi.models.ip_adapter_sd15_text_prior import infer
    from tianyi.models.text_to_image import run_cli

    load = partial(infer.load_pipeline, configure=configure_latents)
    run_cli(load, Path(infer.__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
