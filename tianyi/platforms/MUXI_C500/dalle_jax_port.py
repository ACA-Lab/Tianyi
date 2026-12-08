"""Run the original DALL-E BART and VQGAN graphs on MetaX C500."""

import torch
from torch.nn import functional as F


class Weights:
    def __init__(self, state, device, *, vqgan=False):
        self.device = device
        self.values = {}
        for name, tensor in state:
            fp32 = (
                vqgan
                or "LayerNorm" in name
                or "layernorm_embedding" in name
                or "final_ln" in name
                or name.endswith(".embedding")
            )
            dtype = torch.float32 if fp32 else torch.float16
            self.values[name] = tensor.to(device=device, dtype=dtype)

    def get(self, name):
        return self.values[name]

    def linear(self, x, prefix):
        y = F.linear(x, self.get(prefix + ".kernel"))
        b = prefix + ".bias"
        if b in self.values:
            y = y + self.get(b)
        return y

    def embed(self, ids, prefix):
        return F.embedding(ids, self.get(prefix + ".embedding"))

    def group_norm(self, x, prefix):
        return F.group_norm(
            x, 32, self.get(prefix + ".scale"), self.get(prefix + ".bias"), 1e-6
        )

    def conv(self, x, prefix, stride=1, padding=1):
        y = F.conv2d(x, self.get(prefix + ".kernel"), stride=stride, padding=padding)
        if prefix + ".bias" in self.values:
            y = y + self.get(prefix + ".bias").reshape(1, -1, 1, 1)
        return y


class DalleBartC500(Weights):
    def __init__(self, state, config, device):
        super().__init__(state, device)
        self.width = config.d_model
        self.heads = config.encoder_attention_heads
        self.head_width = self.width // self.heads
        self.encoder_layers = config.encoder_layers
        self.decoder_layers = config.decoder_layers
        self.layer = None

    def get(self, name):
        v = super().get(name)
        return v[self.layer] if self.layer is not None and ".layers." in name else v

    def layer_norm(self, x, prefix):
        x32 = x.float()
        mean = x32.mean(-1, keepdim=True)
        var = torch.clamp((x32 * x32).mean(-1, keepdim=True) - mean * mean, min=0)
        mul = torch.rsqrt(var + 1e-5)
        if prefix + ".scale" in self.values:
            mul = mul * self.get(prefix + ".scale")
        y = (x32 - mean) * mul + self.get(prefix + ".bias")
        return y.to(torch.float16)

    def attention(self, x, prefix, kv=None, mask=None, cache=None, position=None):
        b, ql, _ = x.shape
        kv = x if kv is None else kv
        q = (
            self.linear(x, prefix + ".q_proj")
            .reshape(b, ql, self.heads, self.head_width)
            .transpose(1, 2)
        )
        k = (
            self.linear(kv, prefix + ".k_proj")
            .reshape(b, -1, self.heads, self.head_width)
            .transpose(1, 2)
        )
        v = (
            self.linear(kv, prefix + ".v_proj")
            .reshape(b, -1, self.heads, self.head_width)
            .transpose(1, 2)
        )
        if cache is not None:
            cache[0][:, :, position : position + ql] = k
            cache[1][:, :, position : position + ql] = v
            k, v = cache
            mask = torch.arange(256, device=x.device)[None, None, None, :] < (
                position + ql
            )
        scores = torch.matmul(q, k.transpose(-1, -2)) / self.head_width**0.5
        if mask is not None:
            scores = scores + torch.where(
                mask,
                torch.tensor(0, dtype=torch.float16, device=x.device),
                torch.tensor(float("-inf"), dtype=torch.float16, device=x.device),
            )
        u = torch.exp(scores - scores.amax(-1, keepdim=True))
        probs = u / u.sum(-1, keepdim=True)
        y = torch.matmul(probs, v).transpose(1, 2).reshape(b, ql, self.width)
        return self.linear(y, prefix + ".out_proj")

    def glu(self, x, p):
        x = self.layer_norm(x, p + ".LayerNorm_0")
        w = F.gelu(self.linear(x, p + ".Dense_0"), approximate="none")
        v = self.linear(x, p + ".Dense_1")
        x = self.layer_norm(w * v, p + ".LayerNorm_1")
        return self.linear(x, p + ".Dense_2")

    def encode(self, input_ids, attention_mask):
        self.layer = None
        x = self.embed(input_ids, "model.encoder.embed_tokens") + self.embed(
            torch.arange(64, device=input_ids.device)[None, :],
            "model.encoder.embed_positions",
        )
        x = self.layer_norm(x, "model.encoder.layernorm_embedding")
        mask = attention_mask[:, None, None, :].bool()
        for i in range(self.encoder_layers):
            self.layer = i
            p = "model.encoder.layers.FlaxBartEncoderLayers"
            r = x
            x = self.attention(
                self.layer_norm(x, p + ".LayerNorm_0"),
                p + ".FlaxBartAttention_0",
                mask=mask,
            )
            x = r + self.layer_norm(x, p + ".LayerNorm_1")
            x = x + self.glu(x, p + ".GLU_0")
        self.layer = None
        return self.layer_norm(x, "model.encoder.final_ln")

    def init_cache(self):
        return [
            [
                torch.zeros(
                    (1, self.heads, 256, self.head_width),
                    dtype=torch.float16,
                    device=self.device,
                ),
                torch.zeros(
                    (1, self.heads, 256, self.head_width),
                    dtype=torch.float16,
                    device=self.device,
                ),
            ]
            for _ in range(self.decoder_layers)
        ]

    def decode(self, token, encoder, encoder_mask, cache, position):
        self.layer = None
        x = self.embed(token, "model.decoder.embed_tokens") + self.embed(
            torch.tensor([[position]], device=token.device),
            "model.decoder.embed_positions",
        )
        x = self.layer_norm(x, "model.decoder.layernorm_embedding")
        mask = encoder_mask[:, None, None, :].bool()
        for i in range(self.decoder_layers):
            self.layer = i
            p = "model.decoder.layers.FlaxBartDecoderLayers"
            r = x
            x = self.attention(
                self.layer_norm(x, p + ".LayerNorm_0"),
                p + ".FlaxBartAttention_0",
                cache=cache[i],
                position=position,
            )
            x = r + self.layer_norm(x, p + ".LayerNorm_1")
            r = x
            x = self.attention(
                self.layer_norm(x, p + ".LayerNorm_2"),
                p + ".FlaxBartAttention_1",
                kv=encoder,
                mask=mask,
            )
            x = r + self.layer_norm(x, p + ".LayerNorm_3")
            x = x + self.glu(x, p + ".GLU_0")
        self.layer = None
        x = self.layer_norm(x, "model.decoder.final_ln")
        return self.linear(x, "lm_head")[:, 0, :]


class VQGANC500(Weights):
    def __init__(self, state, device):
        super().__init__(state, device, vqgan=True)

    def resnet(self, x, p):
        r = x
        y = self.conv(F.silu(self.group_norm(x, p + ".norm1")), p + ".conv1")
        y = self.conv(F.silu(self.group_norm(y, p + ".norm2")), p + ".conv2")
        if p + ".nin_shortcut.kernel" in self.values:
            r = self.conv(r, p + ".nin_shortcut", padding=0)
        return r + y

    def attn(self, x, p):
        r = x
        n, c, h, w = x.shape
        y = self.group_norm(x, p + ".norm")
        q = self.conv(y, p + ".q", padding=0).reshape(n, c, h * w).transpose(1, 2)
        k = self.conv(y, p + ".k", padding=0).reshape(n, c, h * w)
        v = self.conv(y, p + ".v", padding=0).reshape(n, c, h * w)
        weights = torch.matmul(q, k) * float(c**-0.5)
        weights = torch.softmax(weights, dim=-1)
        y = torch.matmul(v, weights.transpose(-1, -2)).reshape(n, c, h, w)
        return r + self.conv(y, p + ".proj_out", padding=0)

    def decode_code(self, codes):
        x = (
            self.embed(codes, "quantize.embedding")
            .reshape(1, 16, 16, 256)
            .permute(0, 3, 1, 2)
        )
        x = self.conv(x, "post_quant_conv", padding=0)
        x = self.conv(x, "decoder.conv_in")
        x = self.resnet(x, "decoder.mid.block_1")
        x = self.attn(x, "decoder.mid.attn_1")
        x = self.resnet(x, "decoder.mid.block_2")
        # The author decoder repeats the 16 × 16 attention stack after each residual block.
        for level in reversed(range(5)):
            p = f"decoder.up_{level}"
            for i in range(3):
                x = self.resnet(x, p + f".block_{i}")
                if level == 4:
                    for j in range(3):
                        x = self.attn(x, p + f".attn_{j}")
            if level != 0:
                x = self.conv(
                    F.interpolate(x, scale_factor=2, mode="nearest"),
                    p + ".upsample.conv",
                )
        x = self.conv(
            F.silu(self.group_norm(x, "decoder.norm_out")), "decoder.conv_out"
        )
        return x.permute(0, 2, 3, 1)
