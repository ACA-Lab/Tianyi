"""Convert the SRPO R&Q adapter to Diffusers FLUX keys."""

import torch
from diffusers.loaders.lora_conversion_utils import (
    _convert_kohya_flux_lora_to_diffusers,
)
from safetensors.torch import load_file


def convert_lora(path):
    weights = load_file(path, device="cpu")
    final_layers = {}
    for source, target, swap_output in (
        ("adaLN_modulation.1", "norm_out.linear", True),
        ("linear", "proj_out", False),
    ):
        prefix = f"diffusion_model.final_layer.{source}"
        down = weights.pop(f"{prefix}.lora_down.weight")
        up = weights.pop(f"{prefix}.lora_up.weight")
        alpha = weights.pop(f"{prefix}.alpha").item()
        if swap_output:
            shift, scale = up.chunk(2, dim=0)
            up = torch.cat((scale, shift), dim=0)
        final_layers[f"transformer.{target}.lora_A.weight"] = down * (
            alpha / down.shape[0]
        )
        final_layers[f"transformer.{target}.lora_B.weight"] = up

    adapter = _convert_kohya_flux_lora_to_diffusers(weights)
    adapter.update(final_layers)
    return adapter
