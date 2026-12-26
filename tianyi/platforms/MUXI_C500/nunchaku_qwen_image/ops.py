"""Nunchaku's INT4 SVDQuant and AWQ arithmetic using MetaX PyTorch."""

import torch

GROUP_SIZE = 64


def unpack_svdq_weight(packed, packer):
    out_features, packed_width = packed.shape
    in_features = packed_width * 2
    words = packed.contiguous().view(torch.int32).to(torch.int64)
    nibbles = (words.unsqueeze(-1) >> torch.arange(0, 32, 4, device=packed.device)) & 15
    values = torch.where(nibbles >= 8, nibbles - 16, nibbles).to(torch.int32)
    layout = (
        out_features // packer.mem_n,
        in_features // packer.mem_k,
        packer.num_k_packs,
        packer.num_n_packs,
        packer.num_n_lanes,
        packer.num_k_lanes,
        packer.n_pack_size,
        packer.k_pack_size,
        packer.reg_n,
        packer.reg_k,
    )
    return (
        values.reshape(layout)
        .permute(0, 3, 6, 4, 8, 1, 2, 7, 5, 9)
        .reshape(out_features, in_features)
    )


def unpack_svdq_scale(packed, width, packer):
    scale_pack = min(max(packer.warp_n // packer.num_lanes, 2), 8)
    lanes = min(packer.num_lanes, packer.warp_n // scale_pack)
    packs = packer.warp_n // (scale_pack * lanes)
    groups = packed.numel() // width
    return (
        packed.reshape(
            width // packer.warp_n, groups, packs, lanes // 4, 4, scale_pack // 2, 2
        )
        .permute(0, 2, 3, 5, 4, 6, 1)
        .reshape(width, groups)
    )


def unpack_awq_weight(packed, out_features, in_features):
    words = packed.long().reshape(out_features // 4, in_features // GROUP_SIZE, 4, 2, 4)
    nibbles = (words.unsqueeze(-1) >> torch.arange(0, 32, 4, device=packed.device)) & 15
    return (
        nibbles.reshape(out_features // 4, in_features // GROUP_SIZE, 4, 2, 4, 2, 4)
        .permute(0, 2, 1, 3, 6, 4, 5)
        .reshape(out_features, in_features)
        .to(torch.uint8)
    )


def prepare_quantized_layers(model, svdq_linear, awq_linear, packer_class):
    packer = packer_class(bits=4)
    for layer in model.modules():
        if isinstance(layer, svdq_linear):
            out_features, in_features = layer.out_features, layer.in_features
            weight = unpack_svdq_weight(layer.qweight.detach(), packer)
            groups = weight.reshape(out_features, in_features // GROUP_SIZE, GROUP_SIZE)
            bias = layer.bias
            buffers = {
                "_qgroups": groups.permute(1, 2, 0).contiguous().to(torch.int8),
                "_scales": unpack_svdq_scale(
                    layer.wscales.detach(), out_features, packer
                ),
                "_smooth": unpack_svdq_scale(
                    layer.smooth_factor.detach(), in_features, packer
                ).reshape(in_features),
                "_down": packer.unpack_lowrank_weight(
                    layer.proj_down.detach(), down=True
                ).float(),
                "_up": packer.unpack_lowrank_weight(
                    layer.proj_up.detach(), down=False
                ).float(),
                "_bias": unpack_svdq_scale(bias.detach(), out_features, packer).reshape(
                    out_features
                )
                if bias is not None
                else None,
            }
            for name, value in buffers.items():
                layer.register_buffer(name, value, persistent=False)
        elif isinstance(layer, awq_linear):
            weight = unpack_awq_weight(
                layer.qweight.detach(), layer.out_features, layer.in_features
            )
            layer.register_buffer("_awq_int", weight, persistent=False)


def quantize_activation(values, smooth, unsigned, shift):
    if shift:
        values = (values + shift).bfloat16()
    scaled = (values.float() / smooth.float()).bfloat16()
    groups = scaled.reshape(values.shape[0], -1, GROUP_SIZE)
    scale = groups.abs().amax(-1).float() * (1.0 / (15.0 if unsigned else 7.0))
    quantized = torch.nan_to_num(
        torch.round(groups.float() * scale.reciprocal().unsqueeze(-1)), nan=0.0
    ).clamp(0 if unsigned else -8, 15 if unsigned else 7)
    return quantized.permute(1, 0, 2).contiguous(), scale.bfloat16().T.contiguous()


def svdq_linear_forward(layer, values, unsigned=False, shift=0.0):
    flat = values.reshape(-1, values.shape[-1])
    activation, scale = quantize_activation(flat, layer._smooth, unsigned, shift)
    accumulator = None
    for start in range(0, activation.shape[0], 8):
        stop = start + 8
        # FP32 represents every integer dot product of two INT4 groups exactly.
        dots = torch.bmm(
            activation[start:stop].float(), layer._qgroups[start:stop].float()
        )
        if accumulator is None:
            accumulator = torch.zeros_like(dots[0], dtype=torch.bfloat16)
        for offset, dot in enumerate(dots):
            group = start + offset
            factor = (
                scale[group, :, None] * layer._scales[:, group][None, :]
            ).bfloat16()
            accumulator = torch.addcmul(accumulator, dot.bfloat16(), factor)
    if layer._bias is not None:
        accumulator = accumulator + layer._bias
    low_rank = torch.mm(flat.float(), layer._down.T).bfloat16()
    result = torch.addmm(accumulator.float(), low_rank.float(), layer._up.T).bfloat16()
    return result.reshape(*values.shape[:-1], layer.out_features)


def svdq_forward(self, values, output=None):
    if self.act_unsigned:
        raise ValueError("Unsigned activations require the fused GELU path")
    result = svdq_linear_forward(self, values)
    if output is not None:
        output.copy_(result.reshape_as(output))
        return output
    return result


def fused_gelu_mlp(values, first, second, pad_size=256):
    hidden = svdq_linear_forward(first, values).float()
    cube = (hidden * hidden) * hidden
    # Round the GELU output before applying the shift to the quantized branch.
    activated = (
        hidden * (0.5 + 0.5 * torch.tanh(0.79788456 * (hidden + 0.044715 * cube)))
    ).bfloat16()
    return svdq_linear_forward(second, activated, unsigned=True, shift=0.171875)


def awq_forward(self, values):
    out_features = self.out_features
    in_features = self.in_features
    weight = self._awq_int.float().reshape(
        out_features, in_features // GROUP_SIZE, GROUP_SIZE
    )
    scales = self.wscales.T[:, :, None].expand_as(weight)
    zeros = self.wzeros.T[:, :, None].expand_as(weight)
    # Native AWQ rounds dequantized weights and products to BF16 before summing.
    dequantized = (
        torch.addcmul(zeros, weight, scales)
        .bfloat16()
        .reshape(out_features, in_features)
    )
    rows = [
        (dequantized * row[None, :]).bfloat16().float().sum(-1).bfloat16()
        for row in values.reshape(-1, in_features)
    ]
    result = torch.stack(rows).reshape(*values.shape[:-1], out_features)
    return result if self.bias is None else result + self.bias
