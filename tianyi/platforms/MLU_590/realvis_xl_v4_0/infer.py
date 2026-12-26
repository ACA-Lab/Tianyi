"""Generate images with RealVisXL v4.0 on MLU590."""

from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/realvis_xl_v4_0/config.json"
LATENT_SHAPE = (1, 4, 128, 128)


def load_mlu_pipeline(config):
    from tianyi.models.stable_diffusion_xl import load_pipeline

    set_precision()
    return load_pipeline(config, device="mlu:0")


@torch.inference_mode()
def generate(pipe, prompt, *, seed, generator_device, **sampling):
    from diffusers.schedulers import scheduling_euler_ancestral_discrete

    counter = 0

    def draw(shape, generator=None, device=None, dtype=None, layout=None):
        nonlocal counter
        if tuple(shape) != LATENT_SHAPE or dtype != torch.float32:
            raise ValueError(
                f"Unexpected RealVisXL noise shape or type: {shape}, {dtype}"
            )
        values = normal_noise(seed % 2**64, counter, 65_536).reshape(shape)
        counter += 1
        return torch.from_numpy(values).to(device)

    latents = draw(LATENT_SHAPE, device=generator_device, dtype=torch.float32)
    # Euler ancestral draws one new noise tensor per scheduler step.
    with patch.object(scheduling_euler_ancestral_discrete, "randn_tensor", draw):
        return pipe(prompt=prompt, latents=latents, **sampling).images[0]


if __name__ == "__main__":
    run_cli(
        load_mlu_pipeline,
        CONFIG,
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )
