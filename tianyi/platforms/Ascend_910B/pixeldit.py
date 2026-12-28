"""PixelDiT image and joint text-image attention on Ascend 910B."""

import torch_npu


def attention(query, key, value, *, attn_mask, dropout_p):
    mask = None
    if attn_mask is not None:
        # The NPU kernel marks excluded positions with True.
        mask = ~attn_mask.expand(
            query.size(0), 1, query.size(-2), key.size(-2)
        ).contiguous()
    return torch_npu.npu_fusion_attention(
        query.bfloat16().contiguous(),
        key.bfloat16().contiguous(),
        value.bfloat16().contiguous(),
        query.size(1),
        "BNSD",
        atten_mask=mask,
        scale=query.size(-1) ** -0.5,
        keep_prob=1.0 - dropout_p,
        inner_precise=0,
    )[0]
