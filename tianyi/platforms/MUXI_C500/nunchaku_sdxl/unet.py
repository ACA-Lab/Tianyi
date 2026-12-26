"""Run Nunchaku SDXL's signed INT4 projections with rank-32 residuals."""

import json

import torch
from diffusers import UNet2DConditionModel
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

from tianyi.platforms.MUXI_C500.nunchaku_z_image_turbo.transformer import (
    GROUP_SIZE,
    unpack_projection,
    unpack_scale,
    unpack_weight,
)


def round_bf16(x):
    return x.bfloat16().float()


class SignedLinear(nn.Module):
    def __init__(self, state, prefix):
        super().__init__()

        def take(name):
            return state.pop(f"{prefix}.{name}")

        weight = unpack_weight(take("qweight"))
        self.out_features, self.in_features = weight.shape
        groups = weight.reshape(self.out_features, -1, GROUP_SIZE)
        scales = unpack_scale(take("wscales"), self.out_features)
        smooth = unpack_scale(take("smooth"), self.in_features)
        take("smooth_orig")
        down = unpack_projection(take("lora_down"), down=True)
        up = unpack_projection(take("lora_up"), down=False)
        bias = None
        if prefix + ".bias" in state:
            bias = unpack_scale(take("bias"), self.out_features).flatten().float()
        self.register_buffer(
            "weight", groups.permute(1, 2, 0).contiguous(), persistent=False
        )
        self.register_buffer(
            "scales", scales.T[:, None, :].float().contiguous(), persistent=False
        )
        self.register_buffer("smooth", smooth.flatten(), persistent=False)
        self.register_buffer("down", down.T.float().contiguous(), persistent=False)
        self.register_buffer("up", up.T.float().contiguous(), persistent=False)
        self.register_buffer("bias", bias, persistent=False)

    def forward(self, x):
        flat = x.reshape(-1, self.in_features)
        groups = (flat / self.smooth).reshape(len(flat), -1, GROUP_SIZE).float()
        step = groups.abs().amax(-1, keepdim=True) * (1.0 / 7.0)
        inv = torch.where(step > 0, step.reciprocal(), 0.0)
        codes = (groups * inv).round().clamp(-7, 7)
        dots = torch.bmm(codes.transpose(0, 1), self.weight.float())
        # Match the BF16 rounding after each group and after the down projection.
        gain = round_bf16(round_bf16(step).transpose(0, 1) * self.scales)
        value = torch.zeros_like(dots[0])
        for i in range(len(dots)):
            value = round_bf16(value + dots[i] * gain[i])
        if self.bias is not None:
            value = round_bf16(value + self.bias)
        residual = round_bf16(flat.float() @ self.down) @ self.up
        return (value + residual).bfloat16().view(*x.shape[:-1], self.out_features)


class SDXLAttention:
    def __call__(
        self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None
    ):
        if attn.is_cross_attention:
            query = attn.to_q(hidden_states)
            key = attn.to_k(encoder_hidden_states)
            value = attn.to_v(encoder_hidden_states)
        else:
            query, key, value = attn.to_qkv(hidden_states).chunk(3, dim=-1)

        def heads(x):
            return x.unflatten(-1, (attn.heads, -1)).transpose(1, 2)

        out = F.scaled_dot_product_attention(
            heads(query), heads(key), heads(value), attn_mask=attention_mask
        )
        out = out.transpose(1, 2).flatten(2).to(query.dtype)
        return attn.to_out[1](attn.to_out[0](out)) / attn.rescale_output_factor


def load_unet(path):
    with safe_open(path, framework="pt", device="cpu") as weights:
        config = json.loads(weights.metadata()["config"])
        state = {k: weights.get_tensor(k) for k in weights.keys()}
    with torch.device("meta"):
        unet = UNet2DConditionModel.from_config(config)

    for key in sorted(
        k.removesuffix(".qweight") for k in state if k.endswith(".qweight")
    ):
        parent, field = key.rsplit(".", 1)
        layer = unet.get_submodule(parent)
        if field == "to_qkv":
            del layer.to_q, layer.to_k, layer.to_v
        setattr(layer, field, SignedLinear(state, key))
        if field in ("to_qkv", "to_q"):
            layer.set_processor(SDXLAttention())
    unet.load_state_dict(state, assign=True)
    return unet.eval()
