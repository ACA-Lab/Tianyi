"""SkyReels attention and positional encodings on MLU590."""

import math
import struct

import torch

_ROPE_CHUNK = 2048
_AUDIO_ROWS = 128


def fused_attention(q, k, v, *, dropout_p=0.0, is_causal=False, scale=None):
    ops = torch.ops.aten
    backend = ops._fused_sdp_choice.default(
        q, k, v, attn_mask=None, dropout_p=dropout_p, is_causal=is_causal, scale=scale
    )
    if backend != torch.nn.attention.SDPBackend.OVERRIDEABLE:
        raise RuntimeError("SkyReels requires fused MLU attention")
    return ops._scaled_dot_product_fused_attention_overrideable.default(
        q,
        k,
        v,
        attn_bias=None,
        dropout_p=dropout_p,
        is_causal=is_causal,
        return_debug_mask=False,
        scale=scale,
    )[0]


def _float32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def audio_attention(q, k, v):
    qh, kh, vh = (tensor.transpose(1, 2) for tensor in (q, k, v))
    output = torch.empty_like(q)
    value = _float32(_float32(1 / math.sqrt(q.shape[-1])) * math.log2(math.e))
    scale = torch.tensor(value, dtype=torch.float32, device=q.device)
    bmm = torch.ops.aten.bmm.dtype
    with torch.autocast(device_type="mlu", enabled=False):
        for frame in range(q.shape[0]):
            key = kh[frame].transpose(-1, -2)
            for start in range(0, q.shape[1], _AUDIO_ROWS):
                stop = min(start + _AUDIO_ROWS, q.shape[1])
                scores = bmm(qh[frame, :, start:stop], key, torch.float32)
                maximum = scores.amax(dim=-1, keepdim=True) * scale
                exponents = torch.exp2(torch.addcmul(-maximum, scores, scale))
                denominator = exponents.sum(dim=-1, keepdim=True, dtype=torch.float32)
                # FA2 casts the unnormalized weights before the value product.
                numerator = bmm(exponents.to(torch.bfloat16), vh[frame], torch.float32)
                rows = (numerator * denominator.reciprocal()).to(torch.bfloat16)
                output[frame, start:stop].copy_(rows.transpose(0, 1))
    return output


def model_attention(kind, q, k, v, *, k_lens=None, window_size=(-1, -1)):
    if window_size != (-1, -1):
        raise ValueError("SkyReels A2V uses the full attention window")
    if k_lens is not None and k_lens.tolist() != [k.shape[1]] * k.shape[0]:
        raise ValueError("SkyReels A2V expects full-length key sequences")
    if kind == "audio":
        return audio_attention(q, k, v)
    q, k, v = (tensor.transpose(1, 2).to(v.dtype) for tensor in (q, k, v))
    return fused_attention(q, k, v).transpose(1, 2)


def sinusoidal_embedding(dim, position, dtype):
    with torch.autocast(device_type="cpu", enabled=False):
        position_cpu = position.cpu().to(torch.float64)
        half = dim // 2
        indices = torch.arange(half, device="cpu").to(position_cpu)
        phases = torch.outer(position_cpu, torch.pow(10000, -indices.div(half)))
        embedding = torch.cat((phases.cos(), phases.sin()), dim=1)
    return embedding.to(dtype).to(position.device)


def rotary_embedding(x, grid_sizes, freqs):
    tokens = x.shape[1]
    channels = x.shape[-1] // 2
    thirds = channels // 3
    time, height, width = freqs.split((channels - 2 * thirds, thirds, thirds), dim=1)
    output = torch.empty_like(x, dtype=torch.float32)
    with torch.autocast(device_type="cpu", enabled=False):
        for batch, (frames, rows, cols) in enumerate(grid_sizes.tolist()):
            if frames * rows * cols != tokens:
                raise ValueError("SkyReels A2V expects an unpadded video grid")
            for start in range(0, tokens, _ROPE_CHUNK):
                stop = min(start + _ROPE_CHUNK, tokens)
                index = torch.arange(start, stop, device="cpu")
                axes = torch.cat(
                    (
                        time[index // (rows * cols)],
                        height[index // cols % rows],
                        width[index % cols],
                    ),
                    dim=-1,
                )
                source = (
                    x[batch, start:stop].cpu().to(torch.float64).unflatten(-1, (-1, 2))
                )
                rotated = torch.view_as_complex(source) * axes[:, None, :]
                result = torch.view_as_real(rotated).flatten(2).float()
                output[batch, start:stop].copy_(result.to(x.device))
    return output
