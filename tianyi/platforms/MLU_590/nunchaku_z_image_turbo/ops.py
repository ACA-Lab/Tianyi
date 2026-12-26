"""MLU operators for the Nunchaku Z-Image INT4 checkpoint."""

import torch

from tianyi.platforms.MLU_590.mit_svdq_int4_flux_fill.mlu_weight_layout import (
    unpack_int4_weight,
    unpack_lowrank,
    unpack_scale,
)


def prepare_weights(transformer, linear_class, fused_class):
    for module in transformer.modules():
        if isinstance(module, fused_class):
            module.out_features = module.qkv_out_features
            unpack_linear(module, prefix="qkv_")
        elif isinstance(module, linear_class):
            unpack_linear(module)


def unpack_linear(module, *, prefix=""):
    weight = getattr(module, f"{prefix}qweight")
    bias = getattr(module, f"{prefix}bias", None)
    channels, packed = weight.shape
    features = packed * 2
    groups = features // 64
    values = {
        "int4_groups": unpack_int4_weight(weight)
        .reshape(channels, groups, 64)
        .permute(1, 2, 0)
        .contiguous()
        .float(),
        "weight_scales": unpack_scale(
            getattr(module, f"{prefix}wscales"), channels, groups
        ),
        "smooth": unpack_scale(
            getattr(module, f"{prefix}smooth_factor"), features, 1
        ).reshape(features),
        "down": unpack_lowrank(getattr(module, f"{prefix}proj_down"), True).float(),
        "up": unpack_lowrank(getattr(module, f"{prefix}proj_up"), False).float(),
        "unpacked_bias": unpack_scale(bias, channels, 1).reshape(channels)
        if bias is not None
        else None,
    }
    for name, tensor in values.items():
        module.register_buffer(name, tensor, persistent=False)


def linear_forward(module, x, output=None):
    shape = x.shape
    flat = x.reshape(-1, shape[-1])
    values = (flat.float() / module.smooth.float()).bfloat16()
    values = values.reshape(flat.shape[0], -1, 64)
    scales = values.abs().amax(-1).float() * (1.0 / 7.0)
    quantized = torch.nan_to_num(
        torch.round(values.float() * scales.reciprocal().unsqueeze(-1)), nan=0.0
    ).clamp(-8, 7)
    dots = torch.bmm(quantized.permute(1, 0, 2).contiguous(), module.int4_groups)

    scales = scales.bfloat16().transpose(0, 1).contiguous()
    acc = torch.zeros_like(dots[0], dtype=torch.bfloat16)
    for group, dot in enumerate(dots):
        factor = (
            scales[group, :, None] * module.weight_scales[None, :, group]
        ).bfloat16()
        acc = torch.addcmul(acc, dot.bfloat16(), factor)

    if module.unpacked_bias is not None:
        acc = acc + module.unpacked_bias
    lowrank = torch.mm(flat.float(), module.down.T).bfloat16()
    result = (
        torch.addmm(acc.float(), lowrank.float(), module.up.T)
        .bfloat16()
        .reshape(*shape[:-1], module.out_features)
    )
    if output is None:
        return result
    output.copy_(result.reshape_as(output))
    return output


def rope_lookup(embedder, ids):
    if embedder.freqs_cis is None:
        embedder.freqs_cis = embedder.precompute_freqs_cis(
            embedder.axes_dims, embedder.axes_lens, theta=embedder.theta
        )
    coordinates = ids.detach().cpu()
    complex_values = torch.cat(
        [freqs[coordinates[:, axis]] for axis, freqs in enumerate(embedder.freqs_cis)],
        dim=-1,
    )
    return torch.view_as_real(complex_values).contiguous().to(ids.device)


def norm_rotary(x, weight, pairs):
    # The fused checkpoint's kernel keeps normalization and rotation in FP32.
    heads = x.reshape(*x.shape[:-1], -1, 128).float()
    inverse_rms = torch.rsqrt(heads.square().mean(-1, keepdim=True) + 1e-6)
    pairs_in = (heads * (inverse_rms * weight.float())).reshape(
        *heads.shape[:-1], 64, 2
    )
    real, imag = pairs_in.unbind(-1)
    cos, sin = pairs.unsqueeze(-3).unbind(-1)
    rotated = torch.stack([real * cos - imag * sin, real * sin + imag * cos], dim=-1)
    return rotated.reshape_as(x).bfloat16()


def fused_forward(module, x, freqs_cis=None):
    query, key, value = linear_forward(module, x).chunk(3, dim=-1)
    query = norm_rotary(query, module.norm_q_weight, freqs_cis)
    key = norm_rotary(key, module.norm_k_weight, freqs_cis)
    return torch.cat([query, key, value], dim=-1)
