"""Encode prompts with the 4-bit Qwen weights from the MLX checkpoint."""

import torch

from .quantization import text_linear, unpack_text


def rms(x, w):
    y = x.float()
    return (w.float() * (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6))).to(
        x.dtype
    )


def input_rms(x, w):
    y = x.float()
    v = y.square().mean(-1, keepdim=True) + 1e-6
    inv = (1.0 / v.double().sqrt()).float()
    return ((y * inv) * w.float()).to(x.dtype)


def rotate(x, cs, sn):
    a, b = x.chunk(2, -1)
    return x * cs + torch.cat((-b, a), dim=-1) * sn


@torch.inference_mode()
def encode(prompt, tokenizer, weights, max_length):
    msg = tokenizer.apply_chat_template(
        [dict(role="user", content=prompt)],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    tr = tokenizer(
        [msg],
        return_tensors="pt",
        max_length=max_length,
        truncation=True,
        padding="max_length",
        add_special_tokens=True,
    )
    ids = tr.input_ids
    x = unpack_text(weights, "model.embed_tokens", ids.flatten()).reshape(
        1, ids.size(1), -1
    )
    n = ids.size(1)
    mask = (
        torch.ones(n, n, dtype=torch.bool).tril()[None, None]
        & tr.attention_mask[:, None, None].bool()
    )
    freq = 1.0 / (1e6 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128))
    pos = torch.arange(n).float()[:, None] * freq[None, :]
    pos = pos.repeat(1, 2)
    cs, sn = pos.cos().to(x.dtype), pos.sin().to(x.dtype)
    out = []

    for j in range(36):
        layer = f"model.layers.{j}."

        def norm(x, key):
            return rms(x, weights[layer + key + ".weight"])

        def apply(x, key):
            return text_linear(x, weights, layer + key)

        u = (
            input_rms(x, weights[layer + "input_layernorm.weight"])
            if j == 0
            else norm(x, "input_layernorm")
        )
        heads = []
        for key in "qkv":
            v = apply(u, "self_attn." + key + "_proj")
            v = v.view(1, n, -1, 128).transpose(1, 2)
            if key != "v":
                v = rotate(norm(v, "self_attn." + key + "_norm"), cs, sn)
            if key != "q":
                v = v.repeat_interleave(4, dim=1)
            heads.append(v.float())
        att = torch.nn.functional.scaled_dot_product_attention(
            *heads, attn_mask=mask
        ).to(x.dtype)
        x = x + apply(att.transpose(1, 2).reshape(1, n, -1), "self_attn.o_proj")
        u = norm(x, "post_attention_layernorm")
        x = x + apply(
            torch.nn.functional.silu(apply(u, "mlp.gate_proj"))
            * apply(u, "mlp.up_proj"),
            "mlp.down_proj",
        )
        if j + 1 in (9, 18, 27):
            out.append(x)
    return torch.cat(out, -1)
