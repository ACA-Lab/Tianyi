"""DALL·E Mini and Mega use scanned Flax BART weights and NormFormer layers."""

import numpy as np
import torch
from flax.serialization import msgpack_restore
from flax.traverse_util import flatten_dict
from torch.nn import functional as F


def load_weights(directory):
    state = msgpack_restore((directory / "flax_model.msgpack").read_bytes())
    weights = {}
    for name, array in flatten_dict(state, sep=".").items():
        # Flax stacks layers on axis zero. Only transpose the dense axes.
        if name.endswith(".kernel"):
            array = array.swapaxes(-1, -2).astype(np.float16)
        weights[name] = torch.from_numpy(np.array(array, order="C", copy=True)).to(
            "mlu:0"
        )
    return weights


def layers(weights, prefix):
    stacked = {
        key.removeprefix(prefix): w
        for key, w in weights.items()
        if key.startswith(prefix)
    }
    count = next(iter(stacked.values())).shape[0]
    return [{key: w[i] for key, w in stacked.items()} for i in range(count)]


def norm(x, weights, name):
    bias = weights[name + ".bias"]
    scale = weights.get(name + ".scale")
    return F.layer_norm(x.float(), (x.shape[-1],), scale, bias, 1e-5).half()


def gelu(x):
    # Match JAX's FP16 rounding before and after erfc.
    arg = -x * float(np.float16(np.sqrt(0.5)))
    return (0.5 * x) * torch.erfc(arg.float()).half()


def feed_forward(x, weights):
    hidden = norm(x, weights, "GLU_0.LayerNorm_0")
    gate = gelu(F.linear(hidden, weights["GLU_0.Dense_0.kernel"]))
    value = F.linear(hidden, weights["GLU_0.Dense_1.kernel"])
    output = norm(gate * value, weights, "GLU_0.LayerNorm_1")
    return x + F.linear(output, weights["GLU_0.Dense_2.kernel"])


def attention(x, weights, *, mask=None, context=None, cache=None, position=None):
    cross = context is not None
    name = "FlaxBartAttention_1" if cross else "FlaxBartAttention_0"
    hidden = norm(x, weights, "LayerNorm_2" if cross else "LayerNorm_0")
    source = context if cross else hidden

    def project(tensor, projection):
        y = F.linear(tensor, weights[f"{name}.{projection}_proj.kernel"])
        return y.reshape(1, -1, y.shape[-1] // 64, 64).transpose(1, 2)

    q = project(hidden, "q")
    k = project(source, "k")
    v = project(source, "v")
    if cache is not None:
        cache[0][:, :, position : position + 1] = k
        cache[1][:, :, position : position + 1] = v
        k, v = cache
        mask = torch.arange(256, device=x.device)[None, None, None, :] <= position

    scores = (q @ k.transpose(-1, -2)) / 8
    scores = scores + torch.where(
        mask, scores.new_zeros(()), scores.new_full((), -torch.inf)
    )
    exp = torch.exp(scores - scores.amax(-1, keepdim=True))
    probs = exp / exp.sum(-1, keepdim=True)
    values = (probs @ v).transpose(1, 2).reshape_as(hidden)
    output = F.linear(values, weights[name + ".out_proj.kernel"])
    return x + norm(output, weights, "LayerNorm_3" if cross else "LayerNorm_1")


class Bart:
    def __init__(self, directory):
        self.weights = load_weights(directory)
        self.encoder = layers(
            self.weights, "model.encoder.layers.FlaxBartEncoderLayers."
        )
        self.decoder = layers(
            self.weights, "model.decoder.layers.FlaxBartDecoderLayers."
        )

    def embed(self, ids, positions, name):
        tokens = F.embedding(ids, self.weights[name + ".embed_tokens.embedding"])
        offsets = F.embedding(
            positions, self.weights[name + ".embed_positions.embedding"]
        )
        return norm(tokens + offsets, self.weights, name + ".layernorm_embedding")

    def encode(self, ids, mask):
        positions = torch.arange(ids.shape[1], device=ids.device)[None, :]
        x = self.embed(ids, positions, "model.encoder")
        for layer in self.encoder:
            x = attention(x, layer, mask=mask)
            x = feed_forward(x, layer)
        return norm(x, self.weights, "model.encoder.final_ln")

    def decode(self, token, position, context, mask, cache):
        x = self.embed(token, token.new_tensor([[position]]), "model.decoder")
        for layer, kv in zip(self.decoder, cache):
            x = attention(x, layer, cache=kv, position=position)
            x = attention(x, layer, context=context, mask=mask)
            x = feed_forward(x, layer)
        x = norm(x, self.weights, "model.decoder.final_ln")
        return F.linear(x, self.weights["lm_head.kernel"])[:, 0, :]
