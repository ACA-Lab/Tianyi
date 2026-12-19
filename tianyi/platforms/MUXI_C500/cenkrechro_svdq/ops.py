"""Group-64 INT4 projections and fused FLUX operations for CenKreChro."""

import torch

from tianyi.platforms.MUXI_C500.nunchaku_qwen_image.ops import unpack_awq_weight


def prepare_awq(layer):
    codes = unpack_awq_weight(layer.qweight, layer.out_features, layer.in_features)
    layer.register_buffer("codes", codes, persistent=False)


def awq_forward(self, x):
    width = self.out_features
    codes = self.codes.float().view(width, -1, 64)
    weight = torch.addcmul(self.wzeros.T[:, :, None], codes, self.wscales.T[:, :, None])
    weight = weight.bfloat16().view(width, self.in_features)
    rows = [
        (weight * row).float().sum(-1).bfloat16()
        for row in x.reshape(-1, self.in_features)
    ]
    result = torch.stack(rows).view(*x.shape[:-1], width)
    return result if self.bias is None else result + self.bias


def svdq_forward(self, x, output=None):
    flat = x.reshape(-1, self.in_features)
    # The GELU offset applies only to the unsigned INT4 branch.
    shifted = flat + 0.171875 if self.act_unsigned else flat
    groups = (
        (shifted.float() / self.smooth.float()).bfloat16().reshape(len(flat), -1, 64)
    )
    limit = 15 if self.act_unsigned else 7
    scale = groups.abs().amax(-1).float() * (1.0 / limit)
    codes = (groups.float() * scale.reciprocal().unsqueeze(-1)).round().nan_to_num()
    codes = (
        codes.clamp(0 if self.act_unsigned else -8, limit).permute(1, 0, 2).contiguous()
    )
    scale = scale.bfloat16().T.contiguous()
    weight = (
        self.integer.reshape(self.out_features, -1, 64).permute(1, 2, 0).contiguous()
    )

    # Each 64-term integer dot is exact in FP32. Round after every BF16 group addition.
    acc = flat.new_zeros((len(flat), self.out_features))
    for start in range(0, len(codes), 8):
        dots = torch.bmm(codes[start : start + 8], weight[start : start + 8].float())
        for i, dot in enumerate(dots, start):
            factor = scale[i, :, None] * self.scales[:, i]
            acc = torch.addcmul(acc, dot.bfloat16(), factor)

    if self.bias is not None:
        acc = acc + self.unpacked_bias
    low = (flat.float() @ self.down).bfloat16()
    result = torch.addmm(acc.float(), low.float(), self.up).bfloat16()
    if output is not None:
        return output.copy_(result.reshape_as(output))
    return result.view(*x.shape[:-1], self.out_features)


def gelu_mlp(x, fc1, fc2):
    values = fc1(x).float()
    cube = values * values * values
    gate = 0.5 + 0.5 * torch.tanh(0.79788456 * (values + 0.044715 * cube))
    return fc2((values * gate).bfloat16())


def qkv_rotary(x, projection, norm_q, norm_k, rotary):
    q, k, v = projection(x).chunk(3, dim=-1)
    sin, cos = rotary[:, : x.shape[1]].squeeze(-2).unbind(-1)
    sin, cos = sin.unsqueeze(2), cos.unsqueeze(2)

    def rotate(values, norm):
        # Fused RMSNorm and RoPE round once, after the rotation.
        heads = values.reshape(*values.shape[:2], -1, 128).float()
        inv = torch.rsqrt(heads.square().sum(-1, keepdim=True) / 128 + norm.eps)
        heads = heads * (inv * norm.weight.float())
        a, b = heads[..., ::2], heads[..., 1::2]
        return (
            torch.stack((a * cos - b * sin, a * sin + b * cos), -1)
            .flatten(2)
            .to(values.dtype)
        )

    return torch.cat((rotate(q, norm_q), rotate(k, norm_k), v), dim=-1)
