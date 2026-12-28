"""JoyAI-Echo's joint audio and video denoising on Ascend."""

import torch
import torch_npu

from tianyi.platforms.Ascend_910B.attention import attention as fp32_attention
from tianyi.platforms.Ascend_910B.noise import PhiloxNoise


class EchoNoise(PhiloxNoise):
    def like(self, x):
        # The sampler draws in storage order, including for transposed latents.
        strides = torch.empty_like(x, device="cpu").stride()
        return super().like(x).as_strided(x.shape, strides)


def attention(q, k, v, mask):
    if q.device.type == "cpu":
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, mask)
    if mask is None:
        return torch_npu.npu_fusion_attention(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            q.shape[1],
            "BNSD",
            scale=q.shape[-1] ** -0.5,
            keep_prob=1.0,
        )[0]

    parts = []
    for start in range(0, q.size(-2), 256):
        rows = slice(start, start + 256)
        bias = mask if mask.size(-2) == 1 else mask[..., rows, :]
        parts.append(fp32_attention(q[..., rows, :], k, v, bias, None))
    return torch.cat(parts, dim=-2)
