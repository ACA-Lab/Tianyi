"""Generate images with the FLUX Yarn Art LoRA on MetaX C500."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.pipelines.flux import pipeline_flux

from tianyi.models.flux_yarn_art import infer
from tianyi.platforms.MUXI_C500 import _flux_t5
from tianyi.platforms.MUXI_C500._linear import project_rank
from tianyi.platforms.MUXI_C500.diffusion_noise import initial_noise


def load_pipeline(config):
    pipe = _flux_t5.load_pipeline(config)
    for name, layer in pipe.transformer.named_modules():
        if ".lora_A." in name and isinstance(layer, torch.nn.Linear):
            layer.forward = partial(project_rank, layer)
    return pipe


if __name__ == "__main__":
    with patch.object(pipeline_flux, "randn_tensor", initial_noise):
        infer.run_cli(
            load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__
        )
