"""Single-device version of Kairos' chunk gated delta rule, state reset per block."""

import torch
from torch import nn
from torch.nn import functional as F


def delta(q, k, v, g, beta):
    # B,H,L,D. 64-token chunks. Form triangular system for corrected updates.
    b, h, t, d = q.shape
    dv = v.shape[-1]

    def unit(x):
        x = x.float()
        return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1.0e-6)

    def pack(x):
        return F.pad(x, (0, 0, 0, (-t) % 64)).reshape(b * h, -1, 64, x.shape[-1])

    q, k, v = pack(unit(q) / d**0.5), pack(unit(k)), pack(v.float())
    g = pack(g.float().unsqueeze(-1)).cumsum(-2)
    beta = pack(beta.float().unsqueeze(-1))
    decay = torch.tril((g - g.transpose(-1, -2)).clamp_max(0).exp())
    a = -torch.tril((k @ k.transpose(-1, -2)) * beta * decay, -1)
    # Lower triangular inverse by merging adjacent diagonal blocks. Avoid
    # a^32 and the cancellation of very large terms in a Neumann series.
    inv = a.new_ones((a.shape[0], a.shape[1], 64, 1, 1))
    for n in (1, 2, 4, 8, 16, 32):
        left = inv[:, :, 0::2].contiguous()
        right = inv[:, :, 1::2].contiguous()
        coupling = (
            a.unfold(-2, 2 * n, 2 * n)
            .unfold(-2, 2 * n, 2 * n)
            .diagonal(dim1=2, dim2=3)
            .movedim(-1, 2)[..., n:, :n]
            .contiguous()
        )
        lower = (right @ coupling) @ left
        inv = torch.cat(
            [
                torch.cat([left, torch.zeros_like(left)], -1),
                torch.cat([lower, right], -1),
            ],
            -2,
        )
    inv = inv.squeeze(2)
    inv = inv * beta.transpose(-1, -2)
    u = inv @ v
    w = inv @ (k * g.exp())
    attn = (q @ k.transpose(-1, -2)) * decay
    e = g[:, :, -1:]
    state = q.new_zeros((b * h, d, dv))
    outputs = []
    for ui, wi, ai, qi, ki, ei in zip(
        *(x.unbind(1) for x in (u, w, attn, q * g.exp(), k * (e - g).exp(), e.exp()))
    ):
        correction = ui - wi @ state
        outputs.append(qi @ state + ai @ correction)
        state = ei * state + ki.transpose(-1, -2) @ correction
    return torch.cat(outputs, 1)[:, :t].reshape(b, h, t, dv)


class GatedDeltaNet(nn.Module):
    def __init__(self, hidden_size, num_heads, norm_eps=1.0e-5, **kw):
        super().__init__()
        self.eps = norm_eps
        self.heads = num_heads
        key = num_heads * 256
        val = num_heads * 512
        self.A_log = nn.Parameter(torch.empty(num_heads))
        self.dt_bias = nn.Parameter(torch.empty(num_heads))
        for n, c in [
            ("q", key),
            ("k", key),
            ("v", val),
            ("a", num_heads),
            ("b", num_heads),
            ("g", val),
        ]:
            setattr(self, n + "_proj", nn.Linear(hidden_size, c, bias=False))
            if n in ["q", "k", "v"]:
                setattr(self, n + "_conv1d", nn.Conv1d(c, c, 4, groups=c, bias=False))
        self.o_norm = nn.RMSNorm(512, eps=norm_eps)
        self.o_proj = nn.Linear(val, hidden_size, bias=False)

    def forward(self, x):
        def project(linear, conv):
            y = F.pad(linear(x), (0, 0, 3, 0))
            w = conv.weight[:, 0, :].float()
            s = 0
            for i in range(4):
                s = s + y[:, i : i + x.size(1)].float() * w[:, i]
            return F.silu(s).to(x.dtype).unflatten(-1, (self.heads, -1)).transpose(1, 2)

        q = project(self.q_proj, self.q_conv1d)
        k = project(self.k_proj, self.k_conv1d)
        v = project(self.v_proj, self.v_conv1d)
        beta = self.b_proj(x).sigmoid().transpose(1, 2)
        g = -self.A_log.float().exp() * F.softplus(
            self.a_proj(x).float() + self.dt_bias
        )
        o = delta(q, k, v, g.transpose(1, 2), beta).transpose(1, 2).to(x.dtype).float()
        gate = self.g_proj(x).unflatten(-1, (self.heads, -1))
        o = (
            o
            * torch.rsqrt(o.square().mean(-1, keepdim=True) + self.eps)
            * self.o_norm.weight.float()
        )
        out = self.o_proj((o * F.silu(gate.float())).flatten(2).to(x.dtype))
        return out, None, None
