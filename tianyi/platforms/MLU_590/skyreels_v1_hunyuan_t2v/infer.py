"""Generate a SkyReels V1 video on a single MLU590."""

import sys
from pathlib import Path


def install_noise():
    import torch
    from skyreelsinfer.pipelines import SkyreelsVideoPipeline

    from tianyi.platforms.MLU_590.a100_noise import normal_noise

    prepare = SkyreelsVideoPipeline.prepare_latents

    def prepare_latents(
        self, batch, channels, height, width, frames, dtype, device, generator, latents
    ):
        # Keep the native generator in sync for the rest of the pipeline.
        sample = prepare(
            self,
            batch,
            channels,
            height,
            width,
            frames,
            dtype,
            device,
            generator,
            latents,
        )
        if latents is not None:
            return sample
        noise, _ = normal_noise(generator.initial_seed(), sample.numel())
        return torch.from_numpy(noise).reshape_as(sample).to(sample)

    SkyreelsVideoPipeline.prepare_latents = prepare_latents


if __name__ in ("__main__", "__mp_main__"):
    # SkyReels spawns the worker even with world_size=1.
    sys.modules["deepspeed"] = None
    sys.modules["transformer_engine"] = None
    sys.modules["xformers"] = None
    install_noise()

if __name__ == "__main__":
    from tianyi.models.skyreels_v1 import generate

    config = Path(__file__).parents[3] / "models/skyreels_v1_hunyuan_t2v/config.json"
    generate(config, image_conditioned=False)
