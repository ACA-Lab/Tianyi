"""Keep Boogu's rotary frequencies in complex128 and bound attention memory."""

import torch
from diffusers.models import embeddings
from torch.nn.functional import scaled_dot_product_attention


def get_1d_rotary_pos_embed(dim, length, **kwargs):
    freqs = embeddings.get_1d_rotary_pos_embed(dim, length, **kwargs)
    # Gather on the NPU without casting the real or imaginary component.
    return freqs.contiguous().view(torch.int32)


def rotate(x, packed):
    from boogu.models.embeddings import apply_rotary_emb

    freqs = packed.cpu().contiguous().view(torch.complex128)
    values = x.cpu()
    if values.size(1) <= 256:
        return apply_rotary_emb(values, freqs, use_real=False).to(x.device)

    result = torch.empty_like(values, memory_format=torch.contiguous_format)
    for start in range(0, values.size(1), 256):
        tokens = slice(start, start + 256)
        result[:, tokens] = apply_rotary_emb(
            values[:, tokens], freqs[:, tokens], use_real=False
        )
    return result.to(x.device)


def attention(query, key, value, *, attn_mask, scale):
    # Each query still attends to the full sequence of keys and values.
    if query.size(-2) <= 512:
        return scaled_dot_product_attention(
            query, key, value, attn_mask=attn_mask, scale=scale
        )

    outputs = []
    for start in range(0, query.size(-2), 512):
        rows = slice(start, start + 512)
        mask = attn_mask
        if mask is not None and mask.size(-2) != 1:
            mask = mask[..., rows, :]
        outputs.append(
            scaled_dot_product_attention(
                query[..., rows, :], key, value, attn_mask=mask, scale=scale
            )
        )
    return torch.cat(outputs, dim=-2)
