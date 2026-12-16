"""Device placement, attention and DDIM noise for VideoCrafter2."""

import torch
from einops import rearrange
from torch.nn import functional as F

from tianyi.platforms.MLU_590.a100_noise import normal_noise


class VideoModule(torch.nn.Module):
    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def dtype(self):
        return next(self.parameters()).dtype


def attention(module, query, key, value, mask):
    query, key, value = (
        rearrange(x, "b n (h d) -> b h n d", h=module.heads).contiguous()
        for x in (query, key, value)
    )
    output = F.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=None if mask is None else mask[:, None].bool(),
        dropout_p=0.0,
        scale=module.scale,
    )
    return module.to_out(rearrange(output, "b h n d -> b n (h d)"))


def draw_noise(sampler, shape, device):
    # Each clip starts with one latent draw, followed by one draw per DDIM step.
    native = torch.randn(shape, device=device)
    noise, sampler.offset = normal_noise(
        torch.mlu.initial_seed(), native.numel(), sampler.offset
    )
    return torch.from_numpy(noise).reshape(shape).to(native)
