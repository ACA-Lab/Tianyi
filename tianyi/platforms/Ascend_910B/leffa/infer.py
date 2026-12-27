"""Transfer appearance with Leffa on Ascend 910B and DensePose on CPU."""

from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.models.autoencoders import vae

from tianyi.models.leffa import infer
from tianyi.platforms.Ascend_910B.ddpm_noise import Philox, scheduler_noise
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.sdxl import use_exact_geglu


def load_pipeline(config):
    use_fp32()
    components = infer.load_pipeline(config)
    use_exact_geglu(components[0].model)
    return components


def edit(components, request, sampling):
    # Two VAE samples and the initial latent share a stream separate from DDPM.
    seed = request["seed"]
    latents = Philox(seed, 3)
    with (
        patch.object(vae, "randn_tensor", latents.draw),
        scheduler_noise(seed, sampling["num_inference_steps"]),
    ):
        infer.edit(components, request, sampling)


if __name__ == "__main__":
    with torch.inference_mode():
        infer.run_cli(
            load_pipeline,
            edit,
            Path(infer.__file__).with_name("config.json"),
            __doc__,
            image_count=2,
            prompt_required=False,
        )
