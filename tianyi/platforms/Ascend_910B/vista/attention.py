"""Vista attention with the head dimension folded into the batch."""

import torch
import torch.nn.functional as F
import torch_npu


def attention(query, key, value, *, causal=False):
    if (
        query.device.type == "npu"
        and query.dtype == torch.float16
        and query.size(-1) == 64
        and not causal
        and min(query.size(1), key.size(1)) >= 128
    ):
        output, *_ = torch_npu.npu_fusion_attention(
            query[:, None],
            key[:, None],
            value[:, None],
            1,
            "BNSD",
            scale=query.size(-1) ** -0.5,
            keep_prob=1.0,
        )
        return output[:, 0]

    # Bound the score matrix for the FP32 VAE and temporal attention.
    batch = max(1, min(2048, 2**24 // (query.size(1) * key.size(1))))
    outputs = []
    for start in range(0, len(query), batch):
        q, k, v = (
            x[start : start + batch, None].contiguous() for x in (query, key, value)
        )
        outputs.append(
            F.scaled_dot_product_attention(q, k, v, is_causal=causal).squeeze(1)
        )
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs)
