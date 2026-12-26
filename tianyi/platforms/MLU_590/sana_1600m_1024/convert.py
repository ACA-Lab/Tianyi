"""Load the original SANA checkpoint with the Diffusers key conversion."""

import torch
from accelerate import init_empty_weights
from diffusers import SanaTransformer2DModel
from diffusers.loaders.single_file_utils import convert_sana_transformer_to_diffusers


def transformer(path):
    state = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
    with init_empty_weights():
        model = SanaTransformer2DModel()
    weights = convert_sana_transformer_to_diffusers(state)
    model.load_state_dict(weights, strict=True, assign=True)
    return model.eval().to(dtype=torch.bfloat16)
