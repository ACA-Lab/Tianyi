"""Build FLUX rotary tables in FP64 on CPU for MLU590."""

import torch
from diffusers.models.embeddings import get_1d_rotary_pos_embed


def rotary_tables(dim, pos, **options):
    if pos.device.type == "mlu" and options.get("freqs_dtype") == torch.float64:
        cos, sin = get_1d_rotary_pos_embed(dim, pos.cpu(), **options)
        return cos.to(pos.device), sin.to(pos.device)
    return get_1d_rotary_pos_embed(dim, pos, **options)
