"""Generate images from the InstantX reference with SD3.5 Large on MLU590."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.instantx_sd35_large_ip_adapter.infer import generate, load_pipeline
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def sample(pipeline, prompt, *, seed, **sampling):
    import pipeline_stable_diffusion_3_ipa as ipa

    randn = ipa.randn_tensor

    def initial_noise(shape, **kwargs):
        # Advance the device generator before replacing the initial BF16 draw.
        native = randn(shape, **kwargs)
        noise = normal_noise(seed, 0, native.numel(), round_words=True)
        return torch.from_numpy(noise).reshape(shape).to(native.dtype).to(native.device)

    with patch.object(ipa, "randn_tensor", initial_noise):
        return generate(
            pipeline, prompt, seed=seed, generator_device="mlu:0", **sampling
        )


if __name__ == "__main__":
    prepare_runtime()
    run_cli(
        partial(load_pipeline, device="mlu:0"),
        Path(__file__).resolve().parents[3]
        / "models/instantx_sd35_large_ip_adapter/config.json",
        __doc__,
        generate=sample,
    )
