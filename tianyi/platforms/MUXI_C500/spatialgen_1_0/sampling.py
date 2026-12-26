"""Use the A100 noise sequence for both SpatialGen diffusion passes."""

import torch
from diffusers.utils.torch_utils import randn_tensor

from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def noise(shape, generator, device, dtype):
    offset = generator.get_offset()
    draw = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
    values = normal(generator.initial_seed(), draw.numel(), start_offset=offset)
    return torch.from_numpy(values).reshape_as(draw).to(draw)


def attention(query, key, value, attn_bias=None, scale=None):
    # Chunk only the queries so each softmax still covers every key.
    outputs = []
    for start in range(0, query.size(-2), 256):
        rows = slice(start, start + 256)
        mask = attn_bias
        if mask is not None and mask.size(-2) != 1:
            mask = mask[..., rows, :]
        outputs.append(
            torch.nn.functional.scaled_dot_product_attention(
                query[..., rows, :], key, value, attn_mask=mask, scale=scale
            )
        )
    return torch.cat(outputs, dim=-2)
