"""PiD attention with a 16-aligned head width on Ascend."""

import torch
import torch.nn.functional as F


def scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0):
    if attn_mask is not None or dropout_p:
        raise ValueError("PiD inference expects unmasked attention without dropout")

    import torch_npu

    width = q.size(-1)
    with torch.autocast("npu", enabled=False):
        inputs = [t.to(v.dtype).transpose(1, 2).contiguous() for t in (q, k, v)]
        # The pixel heads have width 72. Keep their original softmax scale.
        if width % 16:
            inputs = [F.pad(t, (0, -width % 16)) for t in inputs]
        output = torch_npu.npu_fusion_attention(
            *inputs, q.size(1), "BSND", scale=width**-0.5, keep_prob=1.0
        )[0]
        return output[..., :width].transpose(1, 2)
