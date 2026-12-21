"""Run the Ideogram 4 negative-branch LoRA on MetaX C500."""

import math
from pathlib import Path

import torch
from ideogram4.modeling_ideogram4 import Ideogram4Attention

from tianyi.models.ideogram4_native import run_cli
from tianyi.models.ideogram_4_unconditional_lora.infer import configure
from tianyi.platforms.MUXI_C500.ideogram_4_fp8.infer import attention
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def initial_noise(*shape, generator, device, dtype):
    # The native sampler creates a new CUDA generator for each request.
    values = normal(generator.initial_seed(), math.prod(shape))
    return torch.from_numpy(values.reshape(shape)).to(device=device, dtype=dtype)


def configure_c500(pipe, config, sampling):
    configure(pipe, config, sampling)
    pipe.randn = initial_noise
    for model in (pipe.conditional_transformer, pipe.unconditional_transformer):
        for layer in model.modules():
            if isinstance(layer, Ideogram4Attention):
                layer.attention = attention


if __name__ == "__main__":
    model = Path(__file__).resolve().parents[3] / "models/ideogram_4_unconditional_lora"
    run_cli(model / "config.json", __doc__, configure_c500)
