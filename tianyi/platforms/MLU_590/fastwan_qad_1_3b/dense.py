"""Bind the dense QAD tensors to FastVideo's single-card Wan forward passes."""

from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from fastvideo.layers.activation import NewGELU
from fastvideo.layers.rotary_embedding import apply_rotary_emb
from fastvideo.layers.visual_embedding import timestep_embedding
from fastvideo.models.encoders.t5 import T5Attention, T5MultiHeadAttention
from fastvideo.models.wan import transformer as wan
from fastvideo.models.wan.pipeline_config import t5_postprocess_text
from safetensors import safe_open


def load_weights(folder, device):
    weights = {}
    for path in sorted(folder.glob("*.safetensors")):
        with safe_open(str(path), framework="pt") as shard:
            for key in shard.keys():
                weights[key] = shard.get_tensor(key).bfloat16().to(device)
    return weights


def rms(x, weight):
    variance = x.float().square().mean(-1, keepdim=True)
    return (x.float() * torch.rsqrt(variance + 1e-6)).to(x.dtype) * weight


def encode_prompt(weights, inputs):
    x = F.embedding(inputs.input_ids, weights["shared.weight"])
    positions = torch.arange(x.shape[1])
    buckets = T5Attention._relative_position_bucket(
        positions[None, :] - positions[:, None]
    ).to(x.device)
    mask = inputs.attention_mask[:, None, None, :] == 0
    attention = T5MultiHeadAttention()
    for i in range(24):
        prefix = f"encoder.block.{i}.layer."
        attn = prefix + "0.SelfAttention."
        norm = rms(x, weights[prefix + "0.layer_norm.weight"])
        qkv = torch.cat([weights[attn + key + ".weight"] for key in "qkv"])
        query, key, value = (
            part.unflatten(-1, (64, 64)) for part in F.linear(norm, qkv).chunk(3, -1)
        )
        bias = F.embedding(buckets, weights[attn + "relative_attention_bias.weight"])
        bias = bias.permute(2, 0, 1)[None].masked_fill(mask, torch.finfo(x.dtype).min)
        x = x + F.linear(attention(query, key, value, bias), weights[attn + "o.weight"])

        norm = rms(x, weights[prefix + "1.layer_norm.weight"])
        dense = prefix + "1.DenseReluDense."
        gate = NewGELU.forward_native(
            None, F.linear(norm, weights[dense + "wi_0.weight"])
        )
        value = F.linear(norm, weights[dense + "wi_1.weight"])
        x = x + F.linear(gate * value, weights[dense + "wo.weight"])

    x = rms(x, weights["encoder.final_layer_norm.weight"])
    return t5_postprocess_text(
        SimpleNamespace(last_hidden_state=x, attention_mask=inputs.attention_mask)
    )


def attention(query, key, value):
    out = F.scaled_dot_product_attention(
        query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
    )
    return out.transpose(1, 2)


def self_attention(query, key, value, original_seq_len, freqs_cis):
    query = apply_rotary_emb(query, freqs_cis, sequence_dim=1)
    key = apply_rotary_emb(key, freqs_cis, sequence_dim=1)
    return attention(query, key, value), None


def projection(weights, name):
    return partial(
        F.linear, weight=weights[name + ".weight"], bias=weights[name + ".bias"]
    )


def attention_projection(weights, name):
    linear = projection(weights, name)

    def forward(x):
        return linear(x), None

    return forward


def bind_attention(layer, weights, prefix):
    layer.to_q = attention_projection(weights, prefix + "to_q")
    layer.to_k = attention_projection(weights, prefix + "to_k")
    layer.to_v = attention_projection(weights, prefix + "to_v")
    layer.to_out = attention_projection(weights, prefix + "to_out.0")
    layer.norm_q = partial(rms, weight=weights[prefix + "norm_q.weight"])
    layer.norm_k = partial(rms, weight=weights[prefix + "norm_k.weight"])


def norm(cls, affine=False):
    return cls(
        1536,
        norm_type="layer",
        eps=1e-6,
        elementwise_affine=affine,
        dtype=torch.float32,
        compute_dtype=torch.float32,
    )


class CrossAttention:
    num_heads = 12
    head_dim = 128
    attn = staticmethod(attention)
    __call__ = wan.WanT2VCrossAttention.forward


class Block:
    num_attention_heads = 12
    attn1 = staticmethod(self_attention)
    __call__ = wan.WanTransformerBlock.forward

    def __init__(self, weights, prefix):
        self.scale_shift_table = weights[prefix + "scale_shift_table"]
        self.norm1 = wan.FP32LayerNorm(1536, eps=1e-6, elementwise_affine=False)
        bind_attention(self, weights, prefix + "attn1.")
        self.attn2 = CrossAttention()
        bind_attention(self.attn2, weights, prefix + "attn2.")
        self.self_attn_residual_norm = norm(wan.ScaleResidualLayerNormScaleShift, True)
        layer = self.self_attn_residual_norm.norm
        layer.weight = torch.nn.Parameter(
            weights[prefix + "norm2.weight"], requires_grad=False
        )
        layer.bias = torch.nn.Parameter(
            weights[prefix + "norm2.bias"], requires_grad=False
        )
        self.cross_attn_residual_norm = norm(wan.ScaleResidualLayerNormScaleShift)
        self.mlp_residual = wan.ScaleResidual()
        self.up = projection(weights, prefix + "ffn.net.0.proj")
        self.down = projection(weights, prefix + "ffn.net.2")

    def ffn(self, x):
        return self.down(F.gelu(self.up(x), approximate="tanh"))


class Conditioning:
    _r_embedder_enabled = False
    __call__ = wan.WanTimeTextImageEmbedding.forward

    def __init__(self, weights):
        linear = partial(projection, weights)
        self.time_in = linear("condition_embedder.time_embedder.linear_1")
        self.time_out = linear("condition_embedder.time_embedder.linear_2")
        self.time_proj = linear("condition_embedder.time_proj")
        self.text_in = linear("condition_embedder.text_embedder.linear_1")
        self.text_out = linear("condition_embedder.text_embedder.linear_2")

    def time_embedder(self, t, timestep_seq_len):
        return self.time_out(
            F.silu(self.time_in(timestep_embedding(t, 256).bfloat16()))
        )

    def time_modulation(self, x):
        return self.time_proj(F.silu(x))

    def text_embedder(self, x):
        return self.text_out(F.gelu(self.text_in(x), approximate="tanh"))


class DenseWan:
    num_attention_heads = 12
    hidden_size = 1536
    patch_size = (1, 2, 2)

    def __init__(self, weights):
        self.patch_embedding = partial(
            F.conv3d,
            weight=weights["patch_embedding.weight"],
            bias=weights["patch_embedding.bias"],
            stride=self.patch_size,
        )
        self.condition_embedder = Conditioning(weights)
        self.blocks = [Block(weights, f"blocks.{i}.") for i in range(30)]
        self.scale_shift_table = weights["scale_shift_table"]
        self.norm_out = norm(wan.LayerNormScaleShift)
        self.proj_out = projection(weights, "proj_out")

    def __call__(self, sample, text, timestep):
        # The dense runner has one complete sequence and no process group.
        with (
            patch.object(wan, "get_sp_world_size", return_value=1),
            patch.object(
                wan, "sequence_model_parallel_shard", lambda x, dim: (x, x.size(dim))
            ),
            patch.object(
                wan,
                "sequence_model_parallel_all_gather_with_unpad",
                lambda x, size, dim: x,
            ),
        ):
            return wan.WanTransformer3DModel.forward(self, sample, text, timestep)
