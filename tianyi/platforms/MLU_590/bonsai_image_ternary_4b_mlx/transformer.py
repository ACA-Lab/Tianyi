"""Flux2 Klein with PrismML's packed 2-bit projections on MLU590."""

import math

import torch
import torch.nn.functional as F

from .packed import qmm


def attention(q, k, v, *, scale, mask=None):
    scores = (q * scale) @ k.transpose(-1, -2)
    if mask is not None:
        scores = scores + mask
    return torch.softmax(scores.float(), dim=-1).to(v.dtype) @ v


def rotate(x, weight, cos, sin):
    # Keep both the RMS reduction and the paired rotation in FP32.
    x = x.float()
    x = x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) / 128 + 1e-6) * weight.float()
    real, imag = x.reshape(*x.shape[:-1], 64, 2).unbind(-1)
    rotated = torch.stack((real * cos + (-imag) * sin, imag * cos + real * sin), dim=-1)
    return rotated.reshape_as(x).bfloat16()


def heads(qkv, norm_q, norm_k, cos, sin):
    def split(offset):
        x = qkv[:, :, offset : offset + 3072]
        return x.reshape(1, x.shape[1], 24, 128).transpose(1, 2)

    return (
        rotate(split(0), norm_q, cos, sin),
        rotate(split(3072), norm_k, cos, sin),
        split(6144),
    )


def attend(q, k, v):
    output = attention(q, k, v, scale=1.0 / math.sqrt(128))
    return output.transpose(1, 2).reshape(1, -1, 3072)


def swiglu(x):
    gate, value = x.chunk(2, dim=-1)
    return F.silu(gate) * value


def normalize(x, modulation):
    shift, scale, _ = modulation
    return F.layer_norm(x, (3072,), 1.0 + scale, shift, 1e-6)


class Transformer:
    def __init__(self, weights):
        self.weights = weights
        # The two streams have different key names but use the same packed layout.
        for i in range(5):
            prefix = f"transformer_blocks.{i}.attn."
            for dest, names in (
                ("img_qkv", ("to_q", "to_k", "to_v")),
                ("txt_qkv", ("add_q_proj", "add_k_proj", "add_v_proj")),
            ):
                for suffix in (".weight", ".scales", ".biases"):
                    weights[prefix + dest + suffix] = torch.cat(
                        [weights.pop(prefix + name + suffix) for name in names]
                    )

    def linear(self, x, name):
        w = self.weights
        result = qmm(
            x.reshape(-1, x.shape[-1]),
            w[name + ".weight"],
            w[name + ".scales"],
            w[name + ".biases"],
            bits=2,
            group_size=128,
        )
        return result.reshape(*x.shape[:-1], -1)

    def timestep(self, step):
        ts = step.reshape(1).bfloat16()
        ts = ts * torch.where(ts.max() <= 1.0, 1000.0, 1.0).to(ts.dtype)
        freq = torch.exp(
            -math.log(10000.0)
            * torch.arange(128, device=step.device, dtype=torch.float32)
            / 128
        )
        phase = ts.float()[:, None] * freq
        embedding = torch.cat([phase.cos(), phase.sin()], 1)
        prefix = "time_guidance_embed.timestep_embedder."
        hidden = F.linear(embedding, self.weights[prefix + "linear_1.weight"].float())
        return F.linear(
            F.silu(hidden), self.weights[prefix + "linear_2.weight"].float()
        ).bfloat16()

    def double_block(self, index, image, text, image_mod, text_mod, rope):
        base = f"transformer_blocks.{index}."
        prefix = base + "attn."
        cos, sin = rope
        length = text.shape[1]
        image_qkv = self.linear(normalize(image, image_mod[0]), prefix + "img_qkv")
        text_qkv = self.linear(normalize(text, text_mod[0]), prefix + "txt_qkv")
        text_heads = heads(
            text_qkv,
            self.weights[prefix + "norm_added_q.weight"],
            self.weights[prefix + "norm_added_k.weight"],
            cos[:length],
            sin[:length],
        )
        image_heads = heads(
            image_qkv,
            self.weights[prefix + "norm_q.weight"],
            self.weights[prefix + "norm_k.weight"],
            cos[length:],
            sin[length:],
        )
        joint = attend(
            *(torch.cat([t, i], dim=2) for t, i in zip(text_heads, image_heads))
        )
        text_out = self.linear(joint[:, :length], prefix + "to_add_out")
        image_out = self.linear(joint[:, length:], prefix + "to_out.0")

        def residual(x, output, modulation, ff):
            x = x + modulation[0][2] * output
            hidden = self.linear(normalize(x, modulation[1]), base + ff + ".linear_in")
            return x + modulation[1][2] * self.linear(
                swiglu(hidden), base + ff + ".linear_out"
            )

        return residual(image, image_out, image_mod, "ff"), residual(
            text, text_out, text_mod, "ff_context"
        )

    def single_block(self, index, x, mod, rope):
        prefix = f"single_transformer_blocks.{index}.attn."
        fused = self.linear(normalize(x, mod), prefix + "to_qkv_mlp_proj")
        qkv = heads(
            fused,
            self.weights[prefix + "norm_q.weight"],
            self.weights[prefix + "norm_k.weight"],
            *rope,
        )
        hidden = torch.cat([attend(*qkv), swiglu(fused[:, :, 3 * 3072 :])], dim=-1)
        return x + mod[2] * self.linear(hidden, prefix + "to_out")

    def __call__(self, x, context, step, rope):
        def dense(h, name):
            w = self.weights[name + ".weight"]
            return (h.reshape(-1, h.shape[-1]) @ w.T).reshape(*h.shape[:-1], -1)

        # Every block within a stream shares its modulation weights.
        emb = F.silu(self.timestep(step))
        image_mod = dense(emb, "double_stream_modulation_img.linear").reshape(
            2, 3, 3072
        )
        text_mod = dense(emb, "double_stream_modulation_txt.linear").reshape(2, 3, 3072)
        single_mod = dense(emb, "single_stream_modulation.linear").reshape(3, 3072)
        scale, shift = dense(emb, "norm_out.linear").reshape(2, 3072)
        image = dense(x, "x_embedder")
        text = dense(context, "context_embedder")
        for i in range(5):
            image, text = self.double_block(i, image, text, image_mod, text_mod, rope)
        hidden = torch.cat([text, image], dim=1)
        for i in range(20):
            hidden = self.single_block(i, hidden, single_mod, rope)
        output = F.layer_norm(
            hidden[:, text.shape[1] :], (3072,), 1.0 + scale, shift, 1e-6
        )
        return dense(output, "proj_out")
