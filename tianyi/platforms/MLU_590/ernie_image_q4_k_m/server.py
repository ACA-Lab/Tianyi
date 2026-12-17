"""Run ERNIE-Image with BF16 Ministral prompt enhancement on MLU590."""

from contextlib import contextmanager
from functools import lru_cache, wraps

import torch

from tianyi.platforms.MLU_590.comfy_z_image_server import run

from . import attention, projection, sampling, tables


@lru_cache(maxsize=3)
def rotary_table(name, device):
    return tables.load(name).view(4096, -1).to(device)


def frequencies(
    head_dim,
    position_ids,
    theta,
    rope_scale=None,
    rope_dims=None,
    device=None,
    interleaved_mrope=False,
):
    if (
        head_dim != 128
        or theta != 1e6
        or rope_scale is not None
        or rope_dims is not None
        or interleaved_mrope
    ):
        raise ValueError("Unexpected Ministral rotary embedding configuration")
    ids = position_ids.to(device)

    def lookup(name):
        values = rotary_table(name, ids.device)
        return (
            values.index_select(0, ids.flatten()).reshape(*ids.shape, -1).unsqueeze(1)
        )

    return lookup("cos"), lookup("sin"), lookup("neg")


def apply_rope(q, k, freqs_cis):
    cos, sin, _ = freqs_cis

    def rotate(x):
        left, right = x.float().chunk(2, -1)
        return torch.cat(
            (left * cos[..., :64] - right * sin, right * cos[..., 64:] + left * sin), -1
        ).bfloat16()

    return rotate(q), rotate(k)


def attend(q, k, v, heads, mask=None, **kwargs):
    if q.size(2) == 1:
        result = attention.decode(q, k, v)
    else:
        if mask.ndim == 2:
            mask = mask[None, None]
        result = attention.prefill(q, k, v, mask)
    return result.transpose(1, 2).reshape(1, q.size(2), -1)


def block_forward(original):
    def forward(
        x,
        attention_mask=None,
        freqs_cis=None,
        optimized_attention=None,
        past_key_value=None,
    ):
        if x.dtype != torch.bfloat16 or x.size(0) != 1 or x.size(-1) != 3072:
            raise ValueError(
                "Expected a single BF16 Ministral sequence with 3072 channels"
            )
        return original(x, attention_mask, freqs_cis, attend, past_key_value)

    return forward


def silu(x):
    return torch.nn.functional.silu(x.contiguous().cpu()).to(x.device)


@contextmanager
def enhancer(llama, model):
    # The graph also uses Ministral for text encoding. Limit the changes to generation.
    saved = []

    def replace(obj, name, value):
        saved.append((obj, name, getattr(obj, name)))
        setattr(obj, name, value)

    def logits(x):
        weight = model.model.embed_tokens.weight
        return projection.linear(x[:, -1:], weight.to(x), True, 1)

    try:
        replace(llama, "precompute_freqs_cis", frequencies)
        replace(llama, "apply_rope", apply_rope)
        replace(model, "sample_token", sampling.sampler(model))
        replace(model, "logits", logits)
        for name, module in model.model.named_modules():
            leaf = name.rsplit(".", 1)[-1]
            if isinstance(module, llama.TransformerBlock):
                replace(module, "forward", block_forward(module.forward))
                replace(module.mlp, "activation", silu)
            elif (
                isinstance(module, llama.RMSNorm)
                and not module.add
                and module.weight.numel() == 3072
            ):
                replace(
                    module,
                    "forward",
                    lambda x, m=module: attention.norm(x, m.weight.to(x), m.eps),
                )
            elif leaf in (
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ):
                parts = {"k_proj": 3, "v_proj": 3, "down_proj": 4}.get(leaf, 1)
                replace(
                    module,
                    "forward",
                    lambda x, m=module, n=parts: projection.linear(
                        x, m.weight.to(x), x.size(1) == 1, n
                    ),
                )
        yield
    finally:
        for obj, name, value in reversed(saved):
            setattr(obj, name, value)


def prepare():
    import comfy.text_encoders.llama as llama

    original = llama.Ministral3_3B.generate

    @wraps(original)
    def generate(self, *args, **kwargs):
        with enhancer(llama, self):
            return original(self, *args, **kwargs)

    llama.Ministral3_3B.generate = generate


if __name__ == "__main__":
    run(prepare)
