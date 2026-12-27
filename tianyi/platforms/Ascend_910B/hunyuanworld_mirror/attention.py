"""Use fused attention for the BF16 backbone and FP32 for camera estimates."""

import torch
import torch_npu


def attention(q, k, v):
    scale = q.shape[-1] ** -0.5
    autocast = torch.is_autocast_enabled(q.device.type)
    with torch.autocast(q.device.type, enabled=False):
        if autocast:
            inputs = [x.bfloat16().contiguous() for x in (q, k, v)]
            return torch_npu.npu_fusion_attention(
                *inputs, q.size(1), "BNSD", scale=scale, keep_prob=1.0
            )[0]
        logits = torch.matmul(q, k.transpose(-2, -1)) * scale
        return torch.matmul(logits.softmax(-1), v)
