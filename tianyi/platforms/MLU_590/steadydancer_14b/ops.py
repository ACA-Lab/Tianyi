"""SteadyDancer sampling and attention on one MLU590."""

import math

import torch
from torch.nn.functional import scaled_dot_product_attention

from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.wan_fun_rotary import grid_rotation

rope_apply = grid_rotation()


def initial_noise(seed, shape, device):
    noise, _ = normal_noise(seed, math.prod(shape))
    noise[noise == 0] = 0.0  # CUDA emits positive zero at the Box-Muller endpoint.
    return torch.from_numpy(noise).view(shape).to(device)


def flash_attention(q, k, v, *, k_lens=None, window_size=(-1, -1)):
    if q.shape[0] != 1 or window_size != (-1, -1):
        raise ValueError("SteadyDancer expects a single clip with full attention")
    length = k.shape[1] if k_lens is None else int(k_lens[0])
    dtype = v.dtype if v.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    output = scaled_dot_product_attention(
        q.to(dtype).transpose(1, 2),
        k[:, :length].to(dtype).transpose(1, 2),
        v[:, :length].to(dtype).transpose(1, 2),
    )
    return output.transpose(1, 2).contiguous().to(q.dtype)
