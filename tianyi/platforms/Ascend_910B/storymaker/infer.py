"""Generate portraits with StoryMaker on Ascend 910B."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.storymaker import infer
from tianyi.platforms.Ascend_910B.ddpm_noise import Philox
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.sdxl import use_exact_geglu


def load_pipeline(config):
    pipe, detector = infer.load_pipeline(config, device="npu:0")
    use_exact_geglu(pipe.unet)
    return pipe, detector


def generate(runtime, request, sampling):
    pipe, _ = runtime
    shape = (
        1,
        pipe.unet.config.in_channels,
        sampling["height"] // pipe.vae_scale_factor,
        sampling["width"] // pipe.vae_scale_factor,
    )
    latents = Philox(request["seed"], 1).draw(
        shape, device=pipe.device, dtype=pipe.unet.dtype
    )
    infer.generate(runtime, request, sampling, latents=latents)


if __name__ == "__main__":
    use_fp32()
    run_cli(
        load_pipeline, generate, Path(infer.__file__).with_name("config.json"), __doc__
    )
