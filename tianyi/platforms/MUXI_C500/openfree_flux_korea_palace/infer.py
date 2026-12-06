"""Run the FLUX Korea Palace LoRA on MetaX C500."""

from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.pipelines.flux import pipeline_flux

from tianyi.models.diffusion_lora import load_pipeline
from tianyi.models.openfree_flux_korea_palace import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500._philox import float32_normal


def randn_tensor(shape, generator, device, dtype):
    # The original CUDA sampler advances one Philox block for the initial latents.
    offset = generator.get_offset()
    noise = float32_normal(generator.initial_seed(), offset, shape)
    generator.set_offset(offset + 4)
    return torch.from_numpy(noise).to(dtype=dtype).to(device=device)


if __name__ == "__main__":
    with patch.object(pipeline_flux, "randn_tensor", randn_tensor):
        run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
