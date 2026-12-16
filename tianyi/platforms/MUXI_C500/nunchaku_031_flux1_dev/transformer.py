"""FLUX double-stream and single-stream blocks for Nunchaku 0.3.1."""

import torch
import torch.nn.functional as F

from .ops import Modulation, Projection, bf16_round


def unpack_rope(packed):
    batch, tokens, width = packed.shape
    tiles = packed.view(batch, tokens // 16, width // 8, 8, 4, 2, 2)
    tiles = tiles.permute(0, 1, 2, 5, 3, 4, 6).reshape(
        batch, tokens // 16, width // 8, 16, 8
    )
    return tiles.transpose(2, 3).reshape(batch, tokens, 64, 1, 2)


def rotate(x, weight, rope):
    x = x.float()
    x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * weight.float()
    a, b = x.unflatten(-1, (64, 2)).unbind(-1)
    sin, cos = rope.transpose(2, 3).unbind(-1)
    return (
        torch.stack([a * cos - b * sin, a * sin + b * cos], -1).flatten(-2).bfloat16()
    )


def attention(q, k, v):
    heads = [t.transpose(1, 2) for t in (q, k, v)]
    return F.scaled_dot_product_attention(*heads).transpose(1, 2).flatten(2)


def normalize(x, shift, scale):
    return F.layer_norm(x, (3072,), eps=1e-6) * scale + shift


class Stream:
    def __init__(self, state, device, *, text=False, single=False):
        suffix = "_context" if text else ""
        norm = "norm" if single else "norm1" + suffix
        self.modulation = Modulation(state, norm + ".linear", device)
        self.qkv = Projection(state, "qkv_proj" + suffix, device)
        self.out = Projection(state, "out_proj" + suffix, device)
        prefix = "norm_added_" if text else "norm_"
        self.norm_q = state[prefix + "q.weight"].to(device)
        self.norm_k = state[prefix + "k.weight"].to(device)
        self.fc1 = Projection(state, "mlp" + suffix + "_fc1", device)
        self.fc2 = Projection(state, "mlp" + suffix + "_fc2", device)

    def project(self, x, rope):
        qkv = self.qkv(x[0]).bfloat16().view(1, -1, 3, 24, 128)
        q, k, v = qkv.unbind(2)
        return rotate(q, self.norm_q, rope), rotate(k, self.norm_k, rope), v

    def mlp(self, x):
        hidden = bf16_round(F.gelu(self.fc1(x[0]), approximate="tanh"))
        return self.fc2(hidden, unsigned=True).bfloat16().unsqueeze(0)

    def prepare(self, x, embedding, rope):
        params = self.modulation(embedding).view(1, -1, 6).unbind(-1)
        shift, scale, gate, mlp_shift, mlp_scale, mlp_gate = params
        return self.project(normalize(x, shift, scale), rope), (
            x,
            gate,
            mlp_shift,
            mlp_scale,
            mlp_gate,
        )

    def finish(self, attended, state):
        x, gate, shift, scale, mlp_gate = state
        x = x + gate * self.out(attended[0]).bfloat16()
        return x + self.mlp(normalize(x, shift, scale)) * mlp_gate


class DoubleBlock:
    def __init__(self, state, device):
        self.image = Stream(state, device)
        self.text = Stream(state, device, text=True)

    def __call__(self, image, text, embedding, image_rope, text_rope):
        image_qkv, image_state = self.image.prepare(image, embedding, image_rope)
        text_qkv, text_state = self.text.prepare(text, embedding, text_rope)
        joint = [torch.cat(pair, dim=1) for pair in zip(text_qkv, image_qkv)]
        txt, img = attention(*joint).split([text.size(1), image.size(1)], dim=1)
        return self.image.finish(img, image_state), self.text.finish(txt, text_state)


class SingleBlock(Stream):
    def __init__(self, state, device):
        super().__init__(state, device, single=True)

    def __call__(self, x, embedding, rope):
        shift, scale, gate = self.modulation(embedding).view(1, -1, 3).unbind(-1)
        hidden = normalize(x, shift, scale)
        attended = attention(*self.project(hidden, rope))
        return x + (self.out(attended[0]).bfloat16() + self.mlp(hidden)) * gate


class QuantizedFluxModel:
    """Implement the Nunchaku extension interface for BF16 inference with INT4 weights."""

    def init(self, fp4, offload, bf16, device):
        if fp4 or offload or not bf16:
            raise ValueError(
                "C500 FLUX requires resident INT4 weights and BF16 activations"
            )
        self.device = torch.device("cuda", device)

    def isBF16(self):
        return True

    def reset(self):
        self.double = []
        self.single = []

    def loadDict(self, state, partial):
        def block(name, index, layer):
            prefix = f"{name}.{index}."
            weights = {
                k.removeprefix(prefix): v.cpu()
                for k, v in state.items()
                if k.startswith(prefix)
            }
            return layer(weights, self.device)

        self.double = [block("transformer_blocks", i, DoubleBlock) for i in range(19)]
        self.single = [
            block("single_transformer_blocks", i, SingleBlock) for i in range(38)
        ]

    def forward(
        self,
        image,
        text,
        temb,
        image_rope,
        text_rope,
        joint_rope,
        control,
        single_control,
        skip,
    ):
        if skip or control is not None or single_control is not None:
            raise ValueError("C500 FLUX supports the base text-to-image pipeline only")
        embedding = F.silu(temb)
        image_rope, text_rope, joint_rope = map(
            unpack_rope, (image_rope, text_rope, joint_rope)
        )
        for layer in self.double:
            image, text = layer(image, text, embedding, image_rope, text_rope)
        x = torch.cat([text, image], dim=1)
        for layer in self.single:
            x = layer(x, embedding, joint_rope)
        return x
