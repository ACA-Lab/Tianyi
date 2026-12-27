"""Nunchaku 0.3.1 FLUX blocks with device-specific INT4 projections."""

import torch
import torch.nn.functional as F


def reciprocal_offsets(positive, negative):
    offsets = torch.zeros(128, dtype=torch.int32)
    offsets[positive] = 1
    offsets[negative] = -1
    return offsets


# PTX approximate reciprocal differs from rounded FP32 division by one ULP
# for these BF16 fraction bits. The divisor is 7 for INT4 and 15 for UINT4.
OFFSETS = {
    7: reciprocal_offsets(
        [0, 10, 34, 42, 55, 65, 72, 77],
        [8, 24, 53, 99, 101, 103, 109, 115, 120, 125],
    ),
    15: reciprocal_offsets([8, 9, 47, 53, 55, 114], [5, 36, 79, 119]),
}


def bf16_round(x):
    return x.bfloat16().float()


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
    def __init__(self, state, device, ops, *, text=False, single=False):
        suffix = "_context" if text else ""
        norm = "norm" if single else "norm1" + suffix
        self.modulation = ops.Modulation(state, norm + ".linear", device)
        self.qkv = ops.Projection(state, "qkv_proj" + suffix, device)
        self.out = ops.Projection(state, "out_proj" + suffix, device)
        prefix = "norm_added_" if text else "norm_"
        self.norm_q = state[prefix + "q.weight"].to(device)
        self.norm_k = state[prefix + "k.weight"].to(device)
        self.fc1 = ops.Projection(state, "mlp" + suffix + "_fc1", device)
        self.fc2 = ops.Projection(state, "mlp" + suffix + "_fc2", device)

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
    def __init__(self, state, device, ops):
        self.image = Stream(state, device, ops)
        self.text = Stream(state, device, ops, text=True)

    def __call__(self, image, text, embedding, image_rope, text_rope):
        image_qkv, image_state = self.image.prepare(image, embedding, image_rope)
        text_qkv, text_state = self.text.prepare(text, embedding, text_rope)
        joint = [torch.cat(pair, dim=1) for pair in zip(text_qkv, image_qkv)]
        txt, img = attention(*joint).split([text.size(1), image.size(1)], dim=1)
        return self.image.finish(img, image_state), self.text.finish(txt, text_state)


class SingleBlock(Stream):
    def __init__(self, state, device, ops):
        super().__init__(state, device, ops, single=True)

    def __call__(self, x, embedding, rope):
        shift, scale, gate = self.modulation(embedding).view(1, -1, 3).unbind(-1)
        hidden = normalize(x, shift, scale)
        attended = attention(*self.project(hidden, rope))
        return x + (self.out(attended[0]).bfloat16() + self.mlp(hidden)) * gate


class FluxBlocks:
    def __init__(self, state, device, ops):
        def load(name, index, layer):
            prefix = f"{name}.{index}."
            weights = {
                key.removeprefix(prefix): value.cpu()
                for key, value in state.items()
                if key.startswith(prefix)
            }
            return layer(weights, device, ops)

        self.double = [load("transformer_blocks", i, DoubleBlock) for i in range(19)]
        self.single = [
            load("single_transformer_blocks", i, SingleBlock) for i in range(38)
        ]

    def __call__(self, image, text, temb, image_rope, text_rope, joint_rope):
        embedding = F.silu(temb)
        for block in self.double:
            image, text = block(image, text, embedding, image_rope, text_rope)
        x = torch.cat([text, image], dim=1)
        for block in self.single:
            x = block(x, embedding, joint_rope)
        return x
