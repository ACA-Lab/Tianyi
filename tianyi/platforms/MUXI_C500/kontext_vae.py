"""Run long FLUX.1 Kontext VAE encoder attention in C500-sized query blocks."""

from functools import wraps

import torch
from torch.nn import functional as F


def use_chunked_encoder_attention(vae):
    encode = vae.encode
    attention = F.scaled_dot_product_attention

    def chunked_attention(query, key, value, *args, **kwargs):
        if query.shape[-2] <= 16384:
            return attention(query, key, value, *args, **kwargs)
        # The VAE uses full, unmasked attention. Split only the query dimension.
        return torch.cat(
            [
                attention(block, key, value, *args, **kwargs)
                for block in query.split(128, dim=-2)
            ],
            dim=-2,
        )

    @wraps(encode)
    def encode_with_chunked_attention(*args, **kwargs):
        previous_attention = F.scaled_dot_product_attention
        F.scaled_dot_product_attention = chunked_attention
        try:
            return encode(*args, **kwargs)
        finally:
            F.scaled_dot_product_attention = previous_attention

    vae.encode = encode_with_chunked_attention
