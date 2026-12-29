"""Transfer a garment with IDM-VTON on Ascend 910B."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

from diffusers.models.autoencoders import vae
from src import tryon_pipeline

from tianyi.models.idm_vton import infer
from tianyi.models.image_to_image import run_cli
from tianyi.platforms.Ascend_910B.ddpm_noise import scheduler_noise
from tianyi.platforms.Ascend_910B.device import use_fp32


def edit(pipe, request, sampling):
    # Only the pose posterior uses the global device generator.
    original = vae.randn_tensor

    def posterior(shape, generator=None, **kwargs):
        sample = original if generator is None else draw
        return sample(shape, generator=generator, **kwargs)

    # The initial latent and two VAE samples precede the DDPM steps.
    steps = sampling["num_inference_steps"] + 3
    with (
        scheduler_noise(request["seed"], steps) as draw,
        patch.object(tryon_pipeline, "randn_tensor", draw),
        patch.object(vae, "randn_tensor", posterior),
    ):
        infer.edit(pipe, request, sampling)


if __name__ == "__main__":
    use_fp32()
    run_cli(
        partial(infer.load_pipeline, device="npu:0"),
        edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        image_count=4,
    )
