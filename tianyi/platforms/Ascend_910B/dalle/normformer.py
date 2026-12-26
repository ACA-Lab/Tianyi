"""DalleBart NormFormer inference with Flax scan axes and per-layer KV caches."""

import os

import torch
from dalle_text import TextNormalizer
from torch.nn import functional as F
from transformers import BartTokenizerFast

from .arrays import flatten, restore


class Bart:
    def __init__(self, root, cfg):
        assert cfg["use_scan"] and cfg["use_glu"] and not cfg["use_bias"]
        assert cfg["ln_positions"] == "normformer" and cfg["normalize_text"]
        self.mega = cfg["d_model"] == 2048
        self.heads = cfg["decoder_attention_heads"]
        self.layers = cfg["decoder_layers"]
        assert (
            cfg["d_model"] == self.heads * 64 and cfg["encoder_layers"] == self.layers
        )
        self.tok = BartTokenizerFast.from_pretrained(str(root), local_files_only=True)
        os.environ["DALLE_MINI_WORD_FREQ"] = str(root / "enwiki-words-frequency.txt")
        self.normalize = TextNormalizer()
        self.weights = {}
        arrays = flatten(restore((root / "flax_model.msgpack").read_bytes()))
        assert len(arrays) == 42
        for key in list(arrays):
            a = arrays.pop(key)
            if key.endswith(".kernel"):
                a = a.swapaxes(-1, -2)
            t = torch.from_numpy(a.copy(order="C"))
            if key.endswith(".kernel"):
                t = t.half()
            self.weights[key] = t.to("npu:0")

    def param(self, name):
        v = self.weights[name]
        return v[self.i] if ".layers." in name else v

    def norm(self, x, name):
        bias = self.param(name + ".bias")
        scale = self.param(name + ".scale") if name + ".scale" in self.weights else None
        if not self.mega:
            return F.layer_norm(x.float(), x.shape[-1:], scale, bias, 1e-5).half()
        # flax.linen.LayerNorm, use_fast_variance=True and FP32 reductions.
        x = x.float()
        mu = x.mean(-1, keepdim=True)
        var = ((x * x).mean(-1, keepdim=True) - mu * mu).clamp_min(0)
        inv = torch.rsqrt(var + 1e-5)
        if scale is not None:
            inv = inv * scale
        return ((x - mu) * inv + bias).half()

    def embed(self, ids, prefix, pos):
        x = F.embedding(ids, self.param(prefix + ".embed_tokens.embedding"))
        p = self.param(prefix + ".embed_positions.embedding")[pos : pos + x.size(1)]
        return self.norm(x + p, prefix + ".layernorm_embedding")

    def linear(self, x, name):
        return F.linear(x, self.param(name + ".kernel"))

    def proj(self, x, p):
        return self.linear(x, p).reshape(x.size(0), -1, self.heads, 64).transpose(1, 2)

    def kv(self, x, p):
        return self.proj(x, p + ".k_proj"), self.proj(x, p + ".v_proj")

    def attention(self, x, p, mask=None, kv=None, cache=None):
        q = self.proj(x, p + ".q_proj")
        k, v = self.kv(x, p) if kv is None else kv
        if cache is not None:
            offset = self.step
            cache[0][:, :, offset : offset + 1] = k
            cache[1][:, :, offset : offset + 1] = v
            k, v = cache
        scores = q @ k.transpose(-1, -2) / 8
        scores = scores.masked_fill(mask, -torch.inf)
        # Preserve the intermediate dtype at each jax.nn.softmax operation.
        if self.mega:
            exp = (scores - scores.amax(-1, keepdim=True)).exp()
            probs = exp / exp.float().sum(-1, keepdim=True).half()
        else:
            probs = scores.softmax(-1)
        out = (probs @ v).transpose(1, 2).reshape(x.shape)
        return self.linear(out, p + ".out_proj")

    def glu(self, x, p):
        y = self.norm(x, p + ".LayerNorm_0")
        h = F.gelu(self.linear(y, p + ".Dense_0")) * self.linear(y, p + ".Dense_1")
        return x + self.linear(self.norm(h, p + ".LayerNorm_1"), p + ".Dense_2")

    def encode(self, prompts):
        b = len(prompts)
        texts = [self.normalize(t) for t in prompts] + [""] * b
        inputs = self.tok(
            texts,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=64,
        )
        mask = ~inputs.attention_mask[:, None, None, :].bool().to("npu:0")
        x = self.embed(inputs.input_ids.to("npu:0"), "model.encoder", 0)
        p = "model.encoder.layers.FlaxBartEncoderLayers"
        for self.i in range(self.layers):
            y = self.attention(
                self.norm(x, p + ".LayerNorm_0"), p + ".FlaxBartAttention_0", mask
            )
            x = self.glu(x + self.norm(y, p + ".LayerNorm_1"), p + ".GLU_0")
        enc = self.norm(x, "model.encoder.final_ln")
        p = "model.decoder.layers.FlaxBartDecoderLayers"
        kv = []
        cache = []
        for self.i in range(self.layers):
            kv.append(self.kv(enc, p + ".FlaxBartAttention_1"))
            cache.append(
                torch.zeros(
                    2, 2 * b, self.heads, 256, 64, dtype=torch.float16, device="npu:0"
                )
            )
        causal = torch.ones(256, 256, dtype=torch.bool).triu(1).to("npu:0")

        def decode(token, step):
            self.step = step
            x = self.embed(token.repeat(2, 1), "model.decoder", step)
            for self.i in range(self.layers):
                y = self.attention(
                    self.norm(x, p + ".LayerNorm_0"),
                    p + ".FlaxBartAttention_0",
                    causal[step],
                    cache=cache[self.i],
                )
                x = x + self.norm(y, p + ".LayerNorm_1")
                y = self.attention(
                    self.norm(x, p + ".LayerNorm_2"),
                    p + ".FlaxBartAttention_1",
                    mask,
                    kv=kv[self.i],
                )
                x = self.glu(x + self.norm(y, p + ".LayerNorm_3"), p + ".GLU_0")
            return (
                self.linear(self.norm(x, "model.decoder.final_ln"), "lm_head")
                .reshape(2, b, -1)
                .transpose(0, 1)
            )

        return decode
