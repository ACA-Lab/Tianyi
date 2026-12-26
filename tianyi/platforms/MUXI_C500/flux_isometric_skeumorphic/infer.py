"""Generate images with the FLUX Isometric Skeumorphic 3D LoRA on MetaX C500."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from diffusers.pipelines.flux import pipeline_flux

from tianyi.models.diffusion_lora import load_pipeline
from tianyi.models.flux_isometric_skeumorphic import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500._philox import philox_words


def source_noise(shape, generator, device, dtype):
    offset = generator.get_offset()
    x, y = philox_words(generator.initial_seed(), offset, int(np.prod(shape)))
    scale = np.float32(2**-32)
    turn = np.float32(2 * np.pi * 2**-32)
    uniform = (x.astype(np.float64) * scale + scale / 2).astype(np.float32)
    angle = (y.astype(np.float64) * turn + turn / 2).astype(np.float32)
    noise = (np.sqrt(np.float32(-2) * np.log(uniform)) * np.sin(angle)).reshape(shape)
    generator.set_offset(offset + 4)
    return torch.from_numpy(noise).to(dtype=dtype).to(device=device)


if __name__ == "__main__":
    with patch.object(pipeline_flux, "randn_tensor", source_noise):
        run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
