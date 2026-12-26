"""Limit the attention workspace for 720p HunyuanVideo clips."""

import torch
import torch.nn.functional as F

from tianyi.platforms.MLU_590.comfy_z_image_server import run


def chunked_attention(q, k, v, mask, **kwargs):
    # Each query still attends to the whole video and text sequence.
    output = torch.empty_like(q)
    for start in range(0, q.shape[-2], 4096):
        rows = slice(start, start + 4096)
        bias = mask
        if mask is not None and mask.shape[-2] != 1:
            bias = mask[..., rows, :]
        output[..., rows, :] = F.scaled_dot_product_attention(
            q[..., rows, :], k, v, attn_mask=bias, **kwargs
        )
    return output


def prepare():
    from comfy import ops

    original = ops.scaled_dot_product_attention

    def attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs):
        if (
            q.device.type == "mlu"
            and q.dtype == k.dtype == v.dtype == torch.bfloat16
            and q.ndim == 4
            and q.shape == k.shape == v.shape
            and q.shape[:2] == (1, 24)
            and q.shape[-1] == 128
            and q.shape[-2] >= 46_000
            and not dropout_p
            and not is_causal
            and not kwargs.get("enable_gqa")
        ):
            return chunked_attention(q, k, v, attn_mask, **kwargs)
        return original(q, k, v, attn_mask, dropout_p, is_causal, **kwargs)

    ops.scaled_dot_product_attention = attention


if __name__ == "__main__":
    run(prepare, convolution_tf32=False)
