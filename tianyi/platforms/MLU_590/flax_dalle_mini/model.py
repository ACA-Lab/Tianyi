"""BART and VQGAN operations for the original Flax DALL·E Mini weights."""

import numpy as np
import torch
from flax.serialization import msgpack_restore
from flax.traverse_util import flatten_dict
from torch.nn import functional as F


def load_weights(directory, *, bart=False):
    state = msgpack_restore((directory / "flax_model.msgpack").read_bytes())
    weights = {}
    for name, value in flatten_dict(state, sep=".").items():
        if not bart and name.startswith(("encoder.", "quant_conv.")):
            continue
        if name.endswith(".kernel"):
            value = value.T if bart else value.transpose(3, 2, 0, 1)
        elif not bart and "norm" in name:
            value = value.reshape(-1)
        # Flax adds FP32 position embeddings before the first layer norm.
        keep_float = (
            "layer_norm" in name
            or "layernorm_embedding" in name
            or name.endswith("embed_positions.embedding")
        )
        dtype = torch.float16 if bart and not keep_float else torch.float32
        tensor = torch.from_numpy(np.array(value, order="C", copy=True))
        weights[name] = tensor.to(dtype).to("mlu:0")
    return weights


class Bart:
    def __init__(self, directory):
        self.weights = load_weights(directory, bart=True)

    def linear(self, x, name):
        x = F.linear(x, self.weights[name + ".kernel"])
        bias = self.weights.get(name + ".bias")
        return x if bias is None else x + bias

    def norm(self, x, name):
        x = x.float()
        mean = x.mean(dim=-1, keepdim=True)
        variance = ((x * x).mean(dim=-1, keepdim=True) - mean * mean).clamp_min(0)
        scale = torch.rsqrt(variance + 1e-5) * self.weights[name + ".scale"]
        return ((x - mean) * scale + self.weights[name + ".bias"]).half()

    def attention(self, x, name, *, context=None, mask=None, cache=None, position=None):
        def project(inputs, layer):
            return (
                self.linear(inputs, name + "." + layer)
                .reshape(1, -1, 16, 64)
                .transpose(1, 2)
            )

        context = x if context is None else context
        query = project(x, "q_proj")
        key = project(context, "k_proj")
        value = project(context, "v_proj")
        if cache is not None:
            cache[0][:, :, position : position + 1] = key
            cache[1][:, :, position : position + 1] = value
            key, value = cache
            mask = (
                torch.arange(key.shape[2], device=x.device)[None, None, None, :]
                <= position
            )

        scores = (query / 8) @ key.transpose(-1, -2)
        scores = scores + torch.where(
            mask, scores.new_tensor(0), scores.new_tensor(float("-inf"))
        )
        # Keep the exponential and its reduction in FP16, as in Flax.
        probs = torch.exp(scores - scores.amax(dim=-1, keepdim=True))
        output = (probs / probs.sum(dim=-1, keepdim=True)) @ value
        return self.linear(
            output.transpose(1, 2).reshape(1, -1, 1024), name + ".out_proj"
        )

    def feed_forward(self, x, layer):
        y = F.gelu(self.linear(x, layer + ".fc1"))
        return self.norm(
            x + self.linear(y, layer + ".fc2"), layer + ".final_layer_norm"
        )

    def encode(self, ids, mask):
        positions = torch.arange(ids.shape[1], device=ids.device)[None, :] + 2
        x = F.embedding(ids, self.weights["model.shared.embedding"])
        x = x + F.embedding(
            positions, self.weights["model.encoder.embed_positions.embedding"]
        )
        x = self.norm(x, "model.encoder.layernorm_embedding")
        for index in range(12):
            layer = f"model.encoder.layers.{index}"
            y = self.attention(x, layer + ".self_attn", mask=mask)
            x = self.norm(x + y, layer + ".self_attn_layer_norm")
            x = self.feed_forward(x, layer)
        return x

    def decode(self, token, context, mask, cache, position):
        x = F.embedding(token, self.weights["model.decoder_embed.embedding"])
        index = token.new_tensor([[position + 2]])
        x = x + F.embedding(
            index, self.weights["model.decoder.embed_positions.embedding"]
        )
        x = self.norm(x, "model.decoder.layernorm_embedding")
        for i, pair in enumerate(cache):
            layer = f"model.decoder.layers.{i}"
            y = self.attention(x, layer + ".self_attn", cache=pair, position=position)
            x = self.norm(x + y, layer + ".self_attn_layer_norm")
            y = self.attention(x, layer + ".encoder_attn", context=context, mask=mask)
            x = self.norm(x + y, layer + ".encoder_attn_layer_norm")
            x = self.feed_forward(x, layer)
        return (self.linear(x, "lm_head") + self.weights["final_logits_bias"])[:, 0, :]


class VQGAN:
    def __init__(self, directory):
        self.weights = load_weights(directory)

    def norm(self, x, name):
        return F.group_norm(
            x, 32, self.weights[name + ".scale"], self.weights[name + ".bias"], 1e-6
        )

    def conv(self, x, name, padding=1):
        x = F.conv2d(x, self.weights[name + ".kernel"], padding=padding)
        return x + self.weights[name + ".bias"].reshape(1, -1, 1, 1)

    def residual(self, x, name):
        y = self.conv(F.silu(self.norm(x, name + ".norm1")), name + ".conv1")
        y = self.conv(F.silu(self.norm(y, name + ".norm2")), name + ".conv2")
        if name + ".nin_shortcut.kernel" in self.weights:
            x = self.conv(x, name + ".nin_shortcut", padding=0)
        return x + y

    def attention(self, x, name):
        y = self.norm(x, name + ".norm")
        q = self.conv(y, name + ".q", padding=0).flatten(2).transpose(1, 2)
        k = self.conv(y, name + ".k", padding=0).flatten(2)
        v = self.conv(y, name + ".v", padding=0).flatten(2)
        weights = torch.softmax((q @ k) * x.shape[1] ** -0.5, dim=-1)
        y = (v @ weights.transpose(1, 2)).reshape_as(x)
        return x + self.conv(y, name + ".proj_out", padding=0)

    def decode(self, codes):
        x = F.embedding(codes, self.weights["quantize.embedding.embedding"])
        x = x.reshape(1, 16, 16, 256).permute(0, 3, 1, 2)
        x = self.conv(x, "post_quant_conv", padding=0)
        x = self.conv(x, "decoder.conv_in")
        x = self.residual(x, "decoder.mid.block_1")
        x = self.attention(x, "decoder.mid.attn_1")
        x = self.residual(x, "decoder.mid.block_2")
        for level in reversed(range(5)):
            name = f"decoder.up_{level}"
            for block in range(3):
                x = self.residual(x, f"{name}.block_{block}")
                # At 16 × 16 the original decoder runs all three attention layers after each block.
                if level == 4:
                    for index in range(3):
                        x = self.attention(x, f"{name}.attn_{index}")
            if level:
                x = self.conv(
                    F.interpolate(x, scale_factor=2, mode="nearest"),
                    name + ".upsample.conv",
                )
        x = self.conv(F.silu(self.norm(x, "decoder.norm_out")), "decoder.conv_out")
        return x[0].permute(1, 2, 0)
