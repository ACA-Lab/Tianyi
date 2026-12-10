"""Generate video with ABot-World 0.5B LF on MLU590."""

import sys
from pathlib import Path

import torch
from torch.nn.functional import scaled_dot_product_attention

ROOT = Path("/opt/tianyi/abot-world")


def attention(
    q,
    k,
    v,
    q_lens=None,
    k_lens=None,
    dropout_p=0.0,
    softmax_scale=None,
    q_scale=None,
    causal=False,
    window_size=(-1, -1),
    deterministic=False,
    dtype=torch.bfloat16,
    version=None,
    **kwargs,
):
    if dropout_p or window_size != (-1, -1):
        raise ValueError("ABot-World uses dense attention without dropout")

    outputs = []
    for index, (query, key, value) in enumerate(zip(q, k, v)):
        query_length = query.shape[0] if q_lens is None else int(q_lens[index])
        key_length = key.shape[0] if k_lens is None else int(k_lens[index])
        query = query[:query_length].to(dtype).transpose(0, 1).unsqueeze(0)
        key = key[:key_length].to(dtype).transpose(0, 1).unsqueeze(0)
        value = value[:key_length].to(dtype).transpose(0, 1).unsqueeze(0)
        if q_scale is not None:
            query = query * q_scale
        output = (
            scaled_dot_product_attention(
                query, key, value, is_causal=causal, scale=softmax_scale
            )
            .squeeze(0)
            .transpose(0, 1)
        )
        if query_length < q.shape[1]:
            padding = output.new_zeros((q.shape[1] - query_length, *output.shape[1:]))
            output = torch.cat((output, padding))
        outputs.append(output)
    return torch.stack(outputs).to(q.dtype)


def main():
    for module in (
        "flash_attn",
        "flash_attn_interface",
        "sageattention",
        "sageattn3",
        "transformer_engine",
        "deepspeed",
    ):
        sys.modules[module] = None

    from tianyi.platforms.MLU_590.precision import set_precision

    torch.mlu.set_device(0)
    set_precision()
    torch.backends.cudnn.allow_tf32 = True

    from wan.modules import attention as native_attention
    from wan.modules import causal_model, model

    native_attention.attention = native_attention.flash_attention = attention
    causal_model.attention = causal_model.flash_attention = attention
    model.flash_attention = attention

    from tianyi.models.abot_world_0_5b_lf.infer import main as run

    run(root=ROOT, device="mlu:0", force_dynamic_swap=True)


if __name__ == "__main__":
    main()
