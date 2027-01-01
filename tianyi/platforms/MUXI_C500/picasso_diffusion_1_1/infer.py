"""Generate Picasso Diffusion 1.1 images on MetaX C500."""

import ctypes
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from diffusers.pipelines.stable_diffusion import pipeline_stable_diffusion
from diffusers.utils.torch_utils import randn_tensor

from tianyi.models.picasso_diffusion_1_1 import infer
from tianyi.platforms.MUXI_C500._fp16_diffusion import use_fp16_convolutions
from tianyi.platforms.MUXI_C500._philox import philox_words
from tianyi.platforms.MUXI_C500.ldm_text2im_large_256.noise import sine


def initial_noise(shape, generator, device, dtype):
    offset = generator.get_offset()
    latent = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
    x, y = philox_words(generator.initial_seed(), offset, latent.numel())
    uniform = (x.astype(np.float32) + 0.5) * np.float32(2**-32)
    step = float(np.float32(2 * np.pi / 2**32))
    phase = ((y.astype(np.float32).astype(np.float64) + 0.5) * step).astype(np.float32)

    # Match scalar logf rounding before the 23-bit sine approximation.
    logf = ctypes.CDLL("libm.so.6").logf
    logf.argtypes = [ctypes.c_float]
    logf.restype = ctypes.c_float
    radius = np.sqrt(-2 * np.fromiter(map(logf, uniform), np.float32, count=len(x)))
    values = (radius * sine(phase)).astype(np.float16)
    return latent.copy_(torch.from_numpy(values).view_as(latent))


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    encoder = pipe.text_encoder
    encoder.set_attn_implementation("eager")
    length = encoder.config.max_position_embeddings
    mask = torch.full(
        (length, length), torch.finfo(encoder.dtype).min, dtype=encoder.dtype
    )
    mask = mask.triu(1)[None, None].to(encoder.device)

    def causal_mask(module, args, kwargs):
        kwargs["causal_attention_mask"] = mask
        return args, kwargs

    for layer in encoder.text_model.encoder.layers:
        layer.self_attn.register_forward_pre_hook(causal_mask, with_kwargs=True)
    use_fp16_convolutions(pipe.unet, fused_bias=True)
    return pipe


if __name__ == "__main__":
    with patch.object(pipeline_stable_diffusion, "randn_tensor", initial_noise):
        infer.run_cli(
            load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__
        )
