"""Apply the JPEG repair LoRA to an original image on MetaX C500."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.pipelines.flux import pipeline_flux_kontext
from diffusers.utils.torch_utils import randn_tensor

from tianyi.models.kontext_jpeg_compression_fix import infer
from tianyi.platforms.MUXI_C500.kontext_vae import use_chunked_encoder_attention
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def load_model(config):
    pipe, prefix = infer.load_pipeline(config)
    use_chunked_encoder_attention(pipe.vae)
    return pipe, prefix


def draw_noise(shape, *, generator, **kwargs):
    noise = randn_tensor(shape, generator=generator, **kwargs)
    values = normal(generator.initial_seed(), noise.numel()) + 0.0
    return noise.copy_(torch.from_numpy(values).view_as(noise))


if __name__ == "__main__":
    with patch.object(pipeline_flux_kontext, "randn_tensor", draw_noise):
        infer.run_cli(
            load_model,
            partial(infer.edit, prepare_image=None),
            Path(infer.__file__).with_name("config.json"),
            __doc__,
        )
