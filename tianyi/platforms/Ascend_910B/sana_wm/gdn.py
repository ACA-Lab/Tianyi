"""SANA-WM's bidirectional gated delta rule and camera branch."""

import torch
from torch import nn
from torch.nn import functional


class ShortConvolution(nn.Conv1d):
    def __init__(self, hidden_size, kernel_size, activation=None):
        if activation is not None:
            raise ValueError("SANA-WM expects a linear depthwise convolution")
        super().__init__(
            hidden_size, hidden_size, kernel_size, groups=hidden_size, bias=False
        )

    def forward(self, x):
        channels = x.transpose(1, 2).contiguous()
        padded = functional.pad(channels, (self.kernel_size[0] - 1, 0))
        return super().forward(padded).transpose(1, 2).contiguous(), None


def rounded(x):
    return x.bfloat16().float()


def dot(x, y):
    # The fused kernel rounds both operands to BF16 and accumulates in FP32.
    return rounded(x) @ rounded(y)


def bidirectional(transition, update, decay, *, vector=False):
    def step(i, state):
        matrix = transition[:, :, i]
        if vector:
            product = (matrix * state.transpose(-2, -1)).sum(-1, keepdim=True)
        else:
            product = dot(matrix, state)
        return decay[:, :, i] * product + update[:, :, i]

    frames = update.shape[2]
    state = torch.zeros_like(update[:, :, 0])
    history = []
    for i in range(frames):
        state = step(i, state)
        history.append(state)

    # Include the current frame only in the forward pass.
    state = torch.zeros_like(state)
    for i in range(frames - 1, 0, -1):
        state = step(i, state)
        history[i - 1] = history[i - 1] + state
    return torch.stack(history, dim=2)


def scan(q, k, v, beta, decay, unrotated=None, eps=None):
    identity = torch.eye(q.shape[-1], device=q.device, dtype=torch.float32)
    beta = beta.float().unsqueeze(-1)
    decay = decay.float()[..., None, None]

    def transition(key):
        return rounded(identity - dot(key.transpose(-2, -1), beta * key))

    update = rounded(dot(k.transpose(-2, -1), beta * v))
    state = bidirectional(transition(k), update, decay)
    output = rounded(dot(q, state))
    if unrotated is None:
        return output

    q0, k0 = unrotated
    update = (beta * k0).sum(-2).unsqueeze(-1)
    norm = bidirectional(transition(k0), update, decay, vector=True)
    weight = rounded((q0 * norm.transpose(-2, -1)).sum(-1, keepdim=True))
    return output / (weight + eps)


def video_scan(
    qkv,
    q_inv_rms,
    k_inv_rms,
    q_norm_weight,
    k_norm_weight,
    rope_cos,
    rope_sin,
    beta,
    decay,
    F,
    S,
    k_scale,
    eps,
):
    batch, length, _, heads, width = qkv.shape

    def split(x):
        return x.transpose(1, 2).reshape(batch, heads, F, S, width)

    def project(raw, inverse, weight, scale):
        x = (
            torch.relu(
                raw.float() * inverse[:, :, None, None] * weight.view(heads, width)
            )
            * scale
        )
        pair = x.reshape(batch, length, heads, width // 2, 2).flip(-1).reshape_as(x)
        return split(x), split(x * rope_cos[:, None, :] + pair * rope_sin[:, None, :])

    q0, q = project(qkv[:, :, 0], q_inv_rms, q_norm_weight, 1.0)
    k0, k = project(qkv[:, :, 1], k_inv_rms, k_norm_weight, k_scale)
    out = scan(q, k, split(qkv[:, :, 2].float()), beta, decay, (q0, k0), eps)
    return (
        out.to(qkv.dtype)
        .reshape(batch, heads, length, width)
        .transpose(1, 2)
        .contiguous()
    )


def camera_scan(q, k, v, beta, decay):
    batch, heads, width, length = q.shape
    frames, tokens = beta.shape[-2:]

    def split(x):
        return x.float().transpose(-2, -1).reshape(batch, heads, frames, tokens, width)

    out = scan(split(q), split(k), split(v), beta, decay)
    return out.reshape(batch, heads, length, width).transpose(-2, -1).contiguous()


def install():
    from diffusion.model.nets import sana_gdn_blocks_triton as blocks
    from diffusion.model.ops.fused_cam_gdn import _torch_cam_prep_reference
    from diffusion.model.ops.fused_gdn import _precompute_inv_rms

    def inverse_rms(qkv, eps):
        width = qkv.size(3) * qkv.size(4)
        return tuple(_precompute_inv_rms(qkv, i, width, eps) for i in range(2))

    blocks.fused_qk_inv_rms = inverse_rms
    blocks.fused_bigdn_func = video_scan
    blocks.cam_prep_func = _torch_cam_prep_reference
    blocks.cam_scan_bidi_chunkwise = camera_scan
