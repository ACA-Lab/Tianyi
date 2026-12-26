"""Generate an image with the FLUX SRPO Rank-128 R&Q LoRA."""

from functools import partial
from pathlib import Path

import torch
from diffusers.loaders.lora_conversion_utils import (
    _convert_kohya_flux_lora_to_diffusers,
)
from safetensors.torch import load_file

from tianyi.models.flux_lora_fp16 import load_pipeline
from tianyi.models.flux_srpo_rank128_rq.convert import convert_lora
from tianyi.models.text_to_image import run_cli


def convert_adapter(adapter):
    weights = load_file(adapter)
    converted_final_layers = {}
    for source, target in (
        ("adaLN_modulation.1", "transformer.norm_out.linear"),
        ("linear", "transformer.proj_out"),
    ):
        prefix = "diffusion_model.final_layer." + source
        down = weights.pop(prefix + ".lora_down.weight")
        up = weights.pop(prefix + ".lora_up.weight")
        alpha = weights.pop(prefix + ".alpha").item()
        if source == "adaLN_modulation.1":
            # The original adapter stores shift before scale. Diffusers reverses them.
            shift, scale = up.chunk(2, dim=0)
            up = torch.cat((scale, shift), dim=0)
        converted_final_layers[target + ".lora_A.weight"] = down * (
            alpha / down.shape[0]
        )
        converted_final_layers[target + ".lora_B.weight"] = up
    converted = _convert_kohya_flux_lora_to_diffusers(weights)
    converted.update(converted_final_layers)
    return converted


if __name__ == "__main__":
    run_cli(
        partial(load_pipeline, convert_lora=convert_lora),
        Path(__file__).with_name("config.json"),
        __doc__,
    )
