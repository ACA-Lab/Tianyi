"""Evaluate SAIL-Recon's masked attention on MetaX C500."""

from torch import cat
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention


def masked_sdpa(query, key, value, mask):
    # Split the query rows while attending to all keys and values.
    rows = 512
    with sdpa_kernel(SDPBackend.MATH):
        return cat(
            [
                scaled_dot_product_attention(
                    query[..., start : start + rows, :],
                    key,
                    value,
                    attn_mask=mask[..., start : start + rows, :],
                )
                for start in range(0, query.size(-2), rows)
            ],
            dim=-2,
        )
