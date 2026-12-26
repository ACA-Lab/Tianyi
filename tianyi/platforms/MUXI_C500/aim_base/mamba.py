"""AiM's one-token Mamba2 recurrence in FP32 on C500."""

import torch
from torch import nn
from torch.nn import functional as F


def layer_norm_fn(
    x, weight, bias, *, eps, residual, prenorm, residual_in_fp32, is_rms_norm
):
    if residual is not None:
        x = x + residual
    normalized = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight
    return (normalized, x) if prenorm else normalized


class RMSNorm(nn.Module):
    def __init__(self, size, eps=1e-5, device=None, dtype=None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(size, device=device, dtype=dtype))
        self.register_parameter("bias", None)

    def forward(self, x):
        return (
            x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps) * self.weight
        )


class Mamba2(nn.Module):
    def __init__(self, d_model, layer_idx, device=None, dtype=None):
        super().__init__()
        self.layer_idx = layer_idx
        self.inner = 2 * d_model
        self.heads = self.inner // 64
        self.channels = self.inner + 2 * 128
        factory = dict(device=device, dtype=dtype)
        self.in_proj = nn.Linear(
            d_model, self.inner + self.channels + self.heads, bias=False, **factory
        )
        self.conv1d = nn.Conv1d(
            self.channels, self.channels, 4, groups=self.channels, padding=3, **factory
        )
        self.dt_bias = nn.Parameter(torch.zeros(self.heads, **factory))
        self.A_log = nn.Parameter(torch.zeros(self.heads, **factory))
        self.D = nn.Parameter(torch.ones(self.heads, **factory))
        self.norm = RMSNorm(self.inner, **factory)
        self.out_proj = nn.Linear(self.inner, d_model, bias=False, **factory)

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None):
        weight = self.in_proj.weight
        conv = weight.new_zeros(batch_size, 4, self.channels).transpose(1, 2)
        state = weight.new_zeros(batch_size, self.heads, 64, 128)
        return conv, state

    def convolve(self, inputs, cache):
        cache.copy_(cache.roll(-1, dims=-1))
        cache[:, :, -1] = inputs
        return (cache * self.conv1d.weight[:, 0]).sum(-1) + self.conv1d.bias

    def update(self, state, x, b, c, dt):
        decay = torch.exp(dt * -torch.exp(self.A_log))
        step = torch.einsum("bh,bn,bhp->bhpn", dt, b, x)
        state.copy_(state * decay[:, :, None, None] + step)
        return torch.einsum("bhpn,bn->bhp", state, c)

    def forward(self, hidden, inference_params):
        conv, state = inference_params.key_value_memory_dict[self.layer_idx]
        if inference_params.seqlen_offset == 0:
            # The captured graph has already used these buffers for warm-up.
            conv.zero_()
            state.zero_()
        gate, inputs, dt = self.in_proj(hidden.squeeze(1)).split(
            [self.inner, self.channels, self.heads], -1
        )
        x, b, c = F.silu(self.convolve(inputs, conv)).split([self.inner, 128, 128], -1)
        x = x.reshape(-1, self.heads, 64)
        y = self.update(state, x, b, c, F.softplus(dt + self.dt_bias))
        y = (y + self.D[:, None] * x).flatten(1)
        return self.out_proj(self.norm(y * F.silu(gate))).unsqueeze(1)
