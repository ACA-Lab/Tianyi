"""Generate images with the FLUX Isometric Skeumorphic 3D LoRA on MetaX C500."""

from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.pipelines.flux import pipeline_flux

from tianyi.models.flux_isometric_skeumorphic import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500._flux_t5 import load_pipeline
from tianyi.platforms.MUXI_C500._philox import float32_normal


def source_noise(shape, generator, device, dtype):
    offset = generator.get_offset()
    noise = float32_normal(generator.initial_seed(), offset, shape, fused_rounding=True)
    generator.set_offset(offset + 4)
    return torch.from_numpy(noise).to(dtype=dtype).to(device=device)


if __name__ == "__main__":
    with patch.object(pipeline_flux, "randn_tensor", source_noise):
        run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
