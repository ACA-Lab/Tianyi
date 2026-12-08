"""Generate images with the FLUX Film Portrait LoRA on MetaX C500."""

import ctypes
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from diffusers.pipelines.flux import pipeline_flux

from tianyi.models.diffusion_lora import load_pipeline
from tianyi.models.shakker_film_portrait import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500._philox import philox_words


def compatible_noise(normal, shape, generator, device, dtype):
    # This FLUX request takes one Philox block for the initial latents.
    offset = generator.get_offset()
    noise = np.empty(shape, dtype=np.float32)
    x, y = philox_words(generator.initial_seed(), offset, noise.size)
    normal(x.ctypes.data, y.ctypes.data, noise.ctypes.data, noise.size)
    generator.set_offset(offset + 4)
    return torch.from_numpy(noise).to(dtype=dtype).to(device=device)


def main():
    normal = ctypes.CDLL("/opt/tianyi/flux-noise/philox_normal.so").philox_normal
    normal.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    normal.restype = None
    with patch.object(pipeline_flux, "randn_tensor", partial(compatible_noise, normal)):
        run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
