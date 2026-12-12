"""Use Nunchaku's INT4 projections with the Diffusers Z-Image transformer."""

import json

import torch
import torch.nn.functional as F
from diffusers.models.attention import FeedForward
from diffusers.models.transformers.transformer_z_image import (
    ZImageTransformer2DModel,
    ZImageTransformerBlock,
)
from safetensors import safe_open
from torch import nn

GROUP_SIZE = 64


def unpack_weight(packed):
    rows, half_width = packed.shape
    # Sign-extend both nibbles before undoing the 128 x 64 MMA tile layout.
    values = torch.stack((packed << 4, packed), dim=-1) >> 4
    return (
        values.reshape(rows // 128, -1, 8, 8, 4, 2, 2, 8)
        .permute(0, 2, 5, 3, 1, 6, 4, 7)
        .reshape(rows, half_width * 2)
    )


def unpack_scale(packed, width):
    return (
        packed.reshape(width // 128, -1, 8, 4, 2, 2)
        .permute(0, 2, 4, 3, 5, 1)
        .reshape(width, -1)
    )


def unpack_projection(packed, *, down):
    width, rank = packed.shape
    tiles = packed.reshape(width // 16, rank // 16, 8, 4, 2, 2, 2)
    if down:
        return tiles.permute(1, 4, 2, 0, 5, 3, 6).reshape(rank, width)
    return tiles.permute(0, 4, 2, 1, 5, 3, 6).reshape(width, rank)


class SVDQLinear(nn.Module):
    def __init__(self, inputs, outputs, rank):
        super().__init__()
        self.register_buffer(
            "qweight", torch.empty(outputs, inputs // 2, dtype=torch.int8)
        )
        self.register_buffer("wscales", torch.empty(inputs // GROUP_SIZE, outputs))
        self.register_buffer("smooth_factor", torch.empty(inputs))
        self.register_buffer("smooth_factor_orig", torch.empty(inputs))
        self.register_buffer("proj_down", torch.empty(inputs, rank))
        self.register_buffer("proj_up", torch.empty(outputs, rank))

    def unpack(self):
        weight = unpack_weight(self.qweight)
        outputs, inputs = weight.shape
        self.qweight = (
            weight.reshape(outputs, -1, GROUP_SIZE).permute(1, 2, 0).contiguous()
        )
        self.wscales = unpack_scale(self.wscales, outputs)
        self.smooth_factor = unpack_scale(self.smooth_factor, inputs).flatten()
        self.proj_down = unpack_projection(self.proj_down, down=True).float()
        self.proj_up = unpack_projection(self.proj_up, down=False).float()

    def forward(self, x):
        flat = x.flatten(0, -2)
        scaled = (flat.float() / self.smooth_factor.float()).bfloat16()
        groups = scaled.reshape(flat.shape[0], -1, GROUP_SIZE)
        scale = groups.abs().amax(-1).float() * (1.0 / 7.0)
        quantized = torch.round(groups.float() * scale.reciprocal().unsqueeze(-1))
        quantized = (
            torch.nan_to_num(quantized, nan=0.0)
            .clamp(-8, 7)
            .transpose(0, 1)
            .contiguous()
        )
        scale = scale.bfloat16().T.contiguous()

        # INT4 group dots are exact in FP32. Round each scaled accumulation to BF16.
        output = flat.new_zeros(flat.shape[0], self.wscales.shape[0])
        for start in range(0, len(quantized), 8):
            dots = torch.bmm(
                quantized[start : start + 8], self.qweight[start : start + 8].float()
            )
            for group, dot in enumerate(dots, start):
                factor = scale[group, :, None] * self.wscales[:, group]
                output = torch.addcmul(output, dot.bfloat16(), factor)

        low = torch.mm(flat.float(), self.proj_down.T).bfloat16()
        result = torch.addmm(output.float(), low.float(), self.proj_up.T)
        return result.bfloat16().reshape(*x.shape[:-1], -1)


def normalize_and_rotate(x, weight, freqs):
    x = x.float()
    x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * weight.float()
    real, imag = x.unflatten(-1, (-1, 2)).unbind(-1)
    cosine, sine = torch.view_as_real(freqs).unsqueeze(2).unbind(-1)
    rotated = torch.stack(
        (real * cosine - imag * sine, real * sine + imag * cosine), dim=-1
    )
    return rotated.flatten(-2).bfloat16().transpose(1, 2)


class Attention(nn.Module):
    def __init__(self, block, rank):
        super().__init__()
        self.head_dim = block.head_dim
        self.norm_q = block.attention.norm_q
        self.norm_k = block.attention.norm_k
        self.to_qkv = SVDQLinear(block.dim, 3 * block.dim, rank)
        self.to_out = nn.Sequential(SVDQLinear(block.dim, block.dim, rank))

    def forward(self, x, attention_mask, freqs_cis):
        q, k, v = self.to_qkv(x).unflatten(-1, (3, -1, self.head_dim)).unbind(2)
        q = normalize_and_rotate(q, self.norm_q.weight, freqs_cis)
        k = normalize_and_rotate(k, self.norm_k.weight, freqs_cis)
        # Each request contains one image. The learned padding tokens attend too.
        out = F.scaled_dot_product_attention(q, k, v.transpose(1, 2))
        return self.to_out(out.transpose(1, 2).flatten(2))


class Gate(nn.Module):
    def forward(self, x):
        gate = x.float()
        return (gate * torch.sigmoid(gate)).bfloat16()


def load_transformer(path, *, torch_dtype):
    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        metadata = checkpoint.metadata()
        rank = json.loads(metadata["quantization_config"])["rank"]
        with torch.device("meta"):
            model = ZImageTransformer2DModel.from_config(json.loads(metadata["config"]))
            for block in model.modules():
                if isinstance(block, ZImageTransformerBlock):
                    block.attention = Attention(block, rank)
                    inner = block.feed_forward.w2.in_features
                    ff = FeedForward(
                        block.dim, inner_dim=inner, activation_fn="swiglu", bias=False
                    )
                    ff.net[0].proj = SVDQLinear(block.dim, 2 * inner, rank)
                    ff.net[0].activation = Gate()
                    ff.net[2] = SVDQLinear(inner, block.dim, rank)
                    block.feed_forward = ff
        model.load_state_dict(
            {key: checkpoint.get_tensor(key) for key in checkpoint.keys()}, assign=True
        )
    model.to(dtype=torch_dtype)
    for layer in model.modules():
        if isinstance(layer, SVDQLinear):
            layer.unpack()
    return model.eval()
