"""Generate comic illustrations with Superhero Diffusion on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

CONFIG = Path(__file__).resolve().parents[3] / "models/superhero_diffusion/config.json"


def load_pipeline(config):
    prepare_runtime()

    import torch
    from diffusers import PNDMScheduler

    from tianyi.models.stable_diffusion import load_single_file

    pipe = load_single_file(config, device="mlu:0", scheduler_class=PNDMScheduler)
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
        # Keep the native generator advance. PNDM's initial noise scale is 1.
        native = prepare(
            batch_size,
            num_channels_latents,
            height,
            width,
            dtype,
            device,
            generator,
            latents,
        )
        if latents is not None:
            return native
        noise = normal_noise(
            generator.initial_seed(), 0, native.numel(), round_words=True
        )
        return torch.from_numpy(noise).reshape(native.shape).half().to(device)

    pipe.prepare_latents = prepare_latents
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline, CONFIG, __doc__, sampling_overrides={"generator_device": "mlu:0"}
    )
