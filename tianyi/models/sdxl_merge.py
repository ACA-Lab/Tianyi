"""Merge SDXL checkpoints using separate coefficients for attention weights."""

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file


def load_weights(source, device="cpu"):
    path = hf_hub_download(**source)
    if path.endswith(".safetensors"):
        return load_file(path, device=device)
    return torch.load(path, map_location=device, weights_only=True)


def merge_unets(sources, mix):
    device = next(iter(sources[0].values())).device
    coefficients = {
        group: torch.tensor(values, device=device) for group, values in mix.items()
    }
    merged = {}
    for key in list(sources[0]):
        group = (
            "attention"
            if any(name in key for name in ("to_k", "to_q", "to_v", "to_out.0"))
            else "convolution"
        )
        stacked = torch.stack([source.pop(key) for source in sources])
        weights = coefficients[group].view((-1,) + (1,) * (stacked.ndim - 1))
        merged[key] = (stacked * weights).sum(dim=0)
    return merged
