"""Merge full-factor LoKr weights into a transformer on its resident device."""

import torch
from safetensors import safe_open


@torch.no_grad()
def merge_lokr(transformer, weight, map_name=str, *, scale=1.0):
    parameters = dict(transformer.named_parameters())
    with safe_open(weight, framework="pt", device="cpu") as state:
        for key in sorted(state.keys()):
            if key.endswith(".lokr_w1"):
                prefix = key.removesuffix(".lokr_w1")
                name = prefix.removeprefix("diffusion_model.") + ".weight"
                parameter = parameters[map_name(name)]
                left = state.get_tensor(key).to(parameter.device, torch.float32)
                right = state.get_tensor(prefix + ".lokr_w2").to(
                    parameter.device, torch.float32
                )
                update = torch.kron(left, right).reshape(parameter.shape)
                parameter.add_(update.to(parameter.dtype), alpha=scale)
