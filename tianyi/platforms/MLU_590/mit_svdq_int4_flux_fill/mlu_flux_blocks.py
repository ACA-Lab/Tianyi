"""Nunchaku FLUX blocks with MLU quantized linears and SDPA.

The outer transformer and rotary formulas follow Nunchaku v1.0.1
(Apache-2.0, commit 00ba7eaf404a5995d865f8ee1cff1ef0f3562062).
"""

from pathlib import Path

import torch
from diffusers import FluxTransformer2DModel
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from .mlu_awq import split_modulation
from .mlu_linear import AWQLinear, W4A4Linear
from .mlu_w4a4 import shifted_gelu


def norm(x):
    assert x.device.type == "mlu"
    return F.layer_norm(x.float(), (x.shape[-1],), eps=1e-6).to(x.dtype)


def fma(x, scale, bias):
    assert x.dtype == scale.dtype == bias.dtype == torch.bfloat16
    # Original SM80 BF16 template materializes scale+positivezero, product, then sum.
    shifted_scale = (scale + 0.0).to(x.dtype)
    product = (x * shifted_scale).to(x.dtype)
    return (product + bias).to(x.dtype)


def silu(x):
    return F.silu(x.float()).to(x.dtype)


class PositionEmbed(nn.Module):
    def forward(self, ids):
        # Coordinate frequencies use FP64 before sin/cos tables move to MLU.
        positions = ids.cpu()
        rotations = []
        for axis, channels in enumerate((16, 56, 56)):
            exponent = torch.arange(0, channels, 2, dtype=torch.float64) / channels
            frequencies = 1.0 / (10000**exponent)
            angles = torch.einsum(
                "...n,d->...nd", positions[None, :, axis], frequencies
            )
            values = torch.stack((angles.sin(), angles.cos()), dim=-1)
            rotations.append(values.reshape(1, -1, channels // 2, 1, 2).float())
        return torch.cat(rotations, dim=-3).unsqueeze(1).to(ids.device)


def qkv_norm_rope(qkv, qweight, kweight, rope):
    b, s, _ = qkv.shape
    q, k, v = qkv.reshape(b, s, 3, 24, 128).unbind(2)

    def prepare(x, w):
        f = x.float()
        # Original CUDA rounds RMS output to BF16 before rotating pairs.
        x = (
            f * (torch.rsqrt(f.square().mean(-1, keepdim=True) + 1e-6) * w.float())
        ).to(x.dtype)
        p = x.float().reshape(b, s, 24, 64, 2)
        sin = rope[:, None, :, 0]
        cos = rope[:, None, :, 1]
        a = p[..., 0]
        z = p[..., 1]
        return (
            torch.stack((a * cos - z * sin, a * sin + z * cos), -1)
            .reshape(b, s, 24, 128)
            .to(x.dtype)
        )

    return prepare(q, qweight), prepare(k, kweight), v


def attention(q, k, v):
    assert all(x.device.type == "mlu" for x in [q, k, v])
    return (
        F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            dropout_p=0.0,
            is_causal=False,
        )
        .transpose(1, 2)
        .contiguous()
        .flatten(2)
    )


class DoubleBlock(nn.Module):
    def __init__(self, linear, rms, *, residual_fma=fma):
        super().__init__()
        self.residual_fma = residual_fma
        self.linear = nn.ModuleDict(linear)
        for k, v in rms.items():
            self.register_buffer(k, v.to("mlu"))

    def modulation(self, x, emb, name):
        parts = split_modulation(self.linear[name](silu(emb)), 6)
        shift, scale, gate, shift_ff, scale_ff, gate_ff = parts
        return (
            self.residual_fma(norm(x), scale[:, None], shift[:, None]),
            gate,
            shift_ff,
            scale_ff,
            gate_ff,
        )

    def feedforward(self, x, prefix):
        y, shift = shifted_gelu(self.linear[prefix + "fc1"](x))
        return self.linear[prefix + "fc2"](y, quant_input=shift, unsigned=True)

    def forward(self, img, txt, emb, img_rope, txt_rope):
        ni, gi, si, ci, gfi = self.modulation(img, emb, "norm1_linear")
        nt, gt, st, ct, gft = self.modulation(txt, emb, "norm1_context_linear")
        qi, ki, vi = qkv_norm_rope(
            self.linear["qkv_proj"](ni), self.norm_q, self.norm_k, img_rope
        )
        qt, kt, vt = qkv_norm_rope(
            self.linear["qkv_proj_context"](nt),
            self.norm_added_q,
            self.norm_added_k,
            txt_rope,
        )
        attended = attention(
            torch.cat((qi, qt), 1), torch.cat((ki, kt), 1), torch.cat((vi, vt), 1)
        )
        ai, at = attended.split((img.shape[1], txt.shape[1]), dim=1)
        img = self.residual_fma(self.linear["out_proj"](ai), gi[:, None], img)
        txt = self.residual_fma(self.linear["out_proj_context"](at), gt[:, None], txt)
        img = self.residual_fma(
            self.feedforward(
                self.residual_fma(norm(img), ci[:, None], si[:, None]), "mlp_"
            ),
            gfi[:, None],
            img,
        )
        txt = self.residual_fma(
            self.feedforward(
                self.residual_fma(norm(txt), ct[:, None], st[:, None]), "mlp_context_"
            ),
            gft[:, None],
            txt,
        )
        return img, txt


class SingleBlock(nn.Module):
    def __init__(self, linear, rms, *, residual_fma=fma):
        super().__init__()
        self.residual_fma = residual_fma
        self.linear = nn.ModuleDict(linear)
        for k, v in rms.items():
            self.register_buffer(k, v.to("mlu"))

    def forward(self, x, emb, rope):
        shift, scale, gate = split_modulation(self.linear["norm_linear"](silu(emb)), 3)
        nx = self.residual_fma(norm(x), scale[:, None], shift[:, None])
        q, k, v = qkv_norm_rope(
            self.linear["qkv_proj"](nx), self.norm_q, self.norm_k, rope
        )
        a = self.linear["out_proj"](attention(q, k, v))
        y, qy = shifted_gelu(self.linear["mlp_fc1"](nx))
        ff = self.linear["mlp_fc2"](y, quant_input=qy, unsigned=True)
        # Original kernels::add rounds the two branches before gated residual FMA.
        out = self.residual_fma((a + ff).to(x.dtype), gate[:, None], x)
        return out


class Blocks(nn.Module):
    def __init__(self, doubles, singles):
        super().__init__()
        self.doubles = nn.ModuleList(doubles)
        self.singles = nn.ModuleList(singles)

    def forward(
        self,
        hidden_states,
        temb,
        encoder_hidden_states,
        image_rotary_emb,
        joint_attention_kwargs=None,
        controlnet_block_samples=None,
        controlnet_single_block_samples=None,
    ):
        assert (
            not joint_attention_kwargs
            and controlnet_block_samples is None
            and controlnet_single_block_samples is None
        )
        img = hidden_states
        txt = encoder_hidden_states
        t = txt.shape[1]
        rope = image_rotary_emb.reshape(-1, 64, 2)
        for block in self.doubles:
            img, txt = block(img, txt, temb, rope[t:], rope[:t])
        x = torch.cat((txt, img), 1)
        for block in self.singles:
            x = block(x, temb, rope)
        return x[:, :t], x[:, t:]


class PackedFluxTransformer(FluxTransformer2DModel):
    def forward(
        self,
        hidden_states,
        encoder_hidden_states=None,
        pooled_projections=None,
        timestep=None,
        img_ids=None,
        txt_ids=None,
        guidance=None,
        joint_attention_kwargs=None,
        controlnet_block_samples=None,
        controlnet_single_block_samples=None,
        return_dict=True,
    ):
        tokens = self.x_embedder(hidden_states)
        timestep = timestep.to(tokens.dtype) * 1000
        if guidance is None:
            conditioning = self.time_text_embed(timestep, pooled_projections)
        else:
            guidance = guidance.to(tokens.dtype) * 1000
            conditioning = self.time_text_embed(timestep, guidance, pooled_projections)
        text = self.context_embedder(encoder_hidden_states)
        if txt_ids.ndim == 3:
            txt_ids = txt_ids[0]
        if img_ids.ndim == 3:
            img_ids = img_ids[0]
        rotary = self.pos_embed(torch.cat((txt_ids, img_ids), dim=0))
        _, tokens = self.transformer_blocks[0](
            tokens,
            conditioning,
            text,
            rotary,
            joint_attention_kwargs,
            controlnet_block_samples,
            controlnet_single_block_samples,
        )
        output = self.proj_out(self.norm_out(tokens, conditioning))
        return Transformer2DModelOutput(sample=output) if return_dict else (output,)


def load_blocks(weights, stream, count, block_class, residual_fma):
    keys = set(weights.keys())
    blocks = []
    consumed = set()
    for index in range(count):
        prefix = f"{stream}.{index}."
        block_keys = {key for key in keys if key.startswith(prefix)}
        roots = sorted(
            key.removesuffix(".qweight")
            for key in block_keys
            if key.endswith(".qweight")
        )
        linears = {}
        used = set()
        for root in roots:
            group = {
                key.removeprefix(root + "."): weights.get_tensor(key)
                for key in block_keys
                if key.startswith(root + ".")
            }
            awq = group["qweight"].dtype == torch.int32
            expected = (
                {"qweight", "wscales", "wzeros", "bias"}
                if awq
                else {
                    "qweight",
                    "wscales",
                    "smooth",
                    "smooth_orig",
                    "bias",
                    "lora_down",
                    "lora_up",
                }
            )
            if set(group) != expected:
                raise ValueError(f"Unexpected packed weights for {root}")
            name = root.removeprefix(prefix).replace(".", "_")
            linears[name] = (AWQLinear if awq else W4A4Linear)(group)
            used.update(f"{root}.{key}" for key in group)
        rms = {}
        for key in sorted(block_keys - used):
            name = key.removeprefix(prefix)
            if not name.endswith(".weight") or not name.startswith("norm_"):
                raise ValueError(f"Unexpected packed tensor {key}")
            rms[name.removesuffix(".weight")] = weights.get_tensor(key)
        if not linears:
            raise ValueError(f"No packed linear layers for {prefix}")
        blocks.append(block_class(linears, rms, residual_fma=residual_fma))
        consumed.update(block_keys)
    return blocks, consumed


def load_transformer(
    root, *, transformer_class=PackedFluxTransformer, residual_fma=fma
):
    root = Path(root)
    config = transformer_class.load_config(root)
    with torch.device("meta"):
        model = transformer_class.from_config(config).to(dtype=torch.bfloat16)

    model.transformer_blocks = nn.ModuleList()
    model.single_transformer_blocks = nn.ModuleList()
    model.to_empty(device="mlu")
    model.load_state_dict(
        load_file(root / "unquantized_layers.safetensors"), strict=True
    )

    with safe_open(root / "transformer_blocks.safetensors", framework="pt") as weights:
        double, double_keys = load_blocks(
            weights, "transformer_blocks", 19, DoubleBlock, residual_fma
        )
        single, single_keys = load_blocks(
            weights, "single_transformer_blocks", 38, SingleBlock, residual_fma
        )
        if double_keys | single_keys != set(weights.keys()):
            raise ValueError("Unexpected tensors in the packed FLUX checkpoint")
    model.transformer_blocks = nn.ModuleList([Blocks(double, single)])
    model.pos_embed = PositionEmbed()
    return model.eval()
