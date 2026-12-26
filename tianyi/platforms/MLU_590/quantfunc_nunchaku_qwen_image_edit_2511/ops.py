"""MLU operators for Nunchaku's Qwen Image Edit INT4 transformer."""

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from tianyi.platforms.MLU_590.mit_svdq_int4_flux_fill.mlu_weight_layout import (
    unpack_awq_int4,
    unpack_int4_weight,
    unpack_lowrank,
    unpack_scale,
)


def cache_buffers(module, **buffers):
    # Decoded weights follow the transformer during component CPU offload.
    for name, tensor in buffers.items():
        module.register_buffer(f"_mlu_{name}", tensor, persistent=False)


def quantize_activation(x, smooth, unsigned):
    adjusted = (x + 0.171875).to(x.dtype) if unsigned else x
    grouped = (adjusted / smooth).to(x.dtype).reshape(x.shape[0], -1, 64)
    limit = 15 if unsigned else 7
    scale = grouped.abs().amax(-1).float() * (1.0 / limit)
    normalized = grouped.float() * scale.reciprocal().unsqueeze(-1)
    quantized = torch.where(
        scale.unsqueeze(-1) == 0, torch.zeros_like(normalized), normalized
    )
    quantized = quantized.round().clamp(0 if unsigned else -8, limit)
    return quantized.to(torch.int8).reshape_as(x), scale.to(x.dtype)


def grouped_dot(activations, ascales, weights, wscales):
    dtype = ascales.dtype
    result = torch.zeros(
        (activations.shape[0], weights.shape[0]), device=activations.device, dtype=dtype
    )
    activations = activations.to(dtype)
    weights = weights.to(dtype)
    # Round the dot and scales to the model dtype before each group's FMA.
    for group in range(activations.shape[1] // 64):
        columns = slice(group * 64, (group + 1) * 64)
        dot = activations[:, columns] @ weights[:, columns].T
        scale = (ascales[:, group, None] * wscales[None, :, group]).to(dtype)
        result = torch.addcmul(result, dot, scale)
    return result


def svd_forward(self, x, output=None):
    assert x.device.type == "mlu" and self.precision == "int4" and self.bias is not None
    channels, packed_width = self.qweight.shape
    features = packed_width * 2
    if not hasattr(self, "_mlu_weight"):
        cache_buffers(
            self,
            weight=unpack_int4_weight(self.qweight),
            scale=unpack_scale(self.wscales, channels, features // 64),
            bias=unpack_scale(self.bias, channels, 1).reshape(channels),
            smooth=unpack_scale(self.smooth_factor, features, 1).reshape(features),
            down=unpack_lowrank(self.proj_down, True),
            up=unpack_lowrank(self.proj_up, False),
        )

    flat = x.reshape(-1, features)
    quantized, scales = quantize_activation(flat, self._mlu_smooth, self.act_unsigned)
    down = flat.float() @ self._mlu_down.float().T
    result = grouped_dot(quantized, scales, self._mlu_weight, self._mlu_scale)
    result = (result + self._mlu_bias).to(x.dtype)
    result = (result.float() + down.to(x.dtype).float() @ self._mlu_up.float().T).to(
        x.dtype
    )
    result = result.reshape(*x.shape[:-1], channels)
    if output is not None:
        output.copy_(result)
        return output
    return result


def awq_forward(self, x):
    assert x.device.type == "mlu"
    channels = self.bias.numel()
    features = self.qweight.numel() * 8 // channels
    if not hasattr(self, "_mlu_weight"):
        weight = unpack_awq_int4(self.qweight, channels, features)
        weight = torch.addcmul(
            self.wzeros.T.float().unsqueeze(-1),
            weight.reshape(channels, features // 64, 64).float(),
            self.wscales.T.float().unsqueeze(-1),
        ).to(self.wscales.dtype)
        cache_buffers(self, weight=weight.reshape(channels, features))

    rows = []
    for row in x.reshape(-1, features):
        result = torch.empty(channels, dtype=x.dtype, device=x.device)
        for start in range(0, channels, 256):
            indices = slice(start, start + 256)
            product = (self._mlu_weight[indices] * row).to(x.dtype)
            result[indices] = product.float().sum(-1).to(x.dtype)
        rows.append(result)
    result = (torch.stack(rows) + self.bias).to(x.dtype)
    return result.reshape(*x.shape[:-1], channels)


def fused_gelu_mlp(x, fc1, fc2):
    hidden = fc1(x)
    values = hidden.float()
    gelu = (
        0.5
        * values
        * (
            1
            + torch.tanh(
                0.7978845608028654 * (values + 0.044715 * values * values * values)
            )
        )
    )
    return fc2(gelu.to(hidden.dtype))


def dispatch_attention_fn(
    query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, backend=None
):
    assert dropout_p == 0.0 and not is_causal and backend is None
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        result = torch.nn.functional.scaled_dot_product_attention(
            query.transpose(1, 2).contiguous(),
            key.transpose(1, 2).contiguous(),
            value.transpose(1, 2).contiguous(),
            attn_mask=attn_mask,
        )
    return result.transpose(1, 2)


def apply_rotary_emb_qwen(x, freqs, use_real=False):
    assert not use_real
    cos, sin = freqs
    real, imag = x.float().reshape(*x.shape[:-1], -1, 2).unbind(-1)
    cos = cos[None, :, None, :]
    sin = sin[None, :, None, :]
    rotation = torch.stack((real * cos - imag * sin, real * sin + imag * cos), dim=-1)
    return rotation.flatten(-2).to(x.dtype)


class MLUQwenEmbedRope(torch.nn.Module):
    """Qwen's signed spatial frequencies represented as cosine/sine pairs."""

    def __init__(self, theta, axes_dim, scale_rope=False):
        super().__init__()
        self.theta = theta
        self.axes_dim = axes_dim
        self.scale_rope = scale_rope

    def forward(self, video_fhw, txt_seq_lens, device):
        positions = torch.arange(4096, dtype=torch.float32, device=device)
        negative = positions.flip(0) * -1 - 1
        axes = [
            1.0
            / torch.pow(
                self.theta,
                torch.arange(0, dim, 2, dtype=torch.float32, device=device).div(dim),
            )
            for dim in self.axes_dim
        ]
        forward = [torch.outer(positions, frequencies) for frequencies in axes]
        backward = [torch.outer(negative, frequencies) for frequencies in axes]
        if isinstance(video_fhw, list):
            video_fhw = video_fhw[0]
        if not isinstance(video_fhw, list):
            video_fhw = [video_fhw]

        videos = []
        text_offset = 0
        for index, (frames, height, width) in enumerate(video_fhw):
            time = forward[0][index : index + frames]
            if self.scale_rope:
                h = torch.cat(
                    (backward[1][-(height - height // 2) :], forward[1][: height // 2])
                )
                w = torch.cat(
                    (backward[2][-(width - width // 2) :], forward[2][: width // 2])
                )
                text_offset = max(text_offset, height // 2, width // 2)
            else:
                h = forward[1][:height]
                w = forward[2][:width]
                text_offset = max(text_offset, height, width)
            angles = torch.cat(
                (
                    time.reshape(frames, 1, 1, -1).expand(frames, height, width, -1),
                    h.reshape(1, height, 1, -1).expand(frames, height, width, -1),
                    w.reshape(1, 1, width, -1).expand(frames, height, width, -1),
                ),
                dim=-1,
            )
            videos.append(angles.reshape(frames * height * width, -1))

        image = torch.cat(videos)
        text = torch.cat(forward, dim=1)[text_offset : text_offset + max(txt_seq_lens)]
        return (image.cos(), image.sin()), (text.cos(), text.sin())
