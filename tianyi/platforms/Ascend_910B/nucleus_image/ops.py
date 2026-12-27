"""NPU operations for the Nucleus mixture-of-experts transformer."""

from contextlib import contextmanager
from functools import lru_cache
from unittest.mock import patch

import torch
import torch.nn.functional as F
import torch_npu
from diffusers.models.transformers import transformer_nucleusmoe_image as nucleus


def project_experts(layer, x, num_tokens_per_expert):
    # The router selects the same number of tokens for each expert.
    groups = x.reshape(len(num_tokens_per_expert), -1, x.shape[-1])
    gate, up = torch.bmm(groups, layer.gate_up_proj).chunk(2, dim=-1)
    output = torch.bmm(F.silu(gate) * up, layer.down_proj)
    return output.flatten(0, 1).type_as(x)


def rotate(x, freqs_cis, use_real=False):
    real, imag = x.float().reshape(*x.shape[:-1], -1, 2).unbind(-1)
    cos, sin = freqs_cis
    pair = real * cos - imag * sin, real * sin + imag * cos
    return torch.stack(pair, dim=-1).flatten(-2).to(x.dtype)


def attention(query, key, value, *, attn_mask=None, **kwargs):
    # Diffusers marks valid keys. The NPU kernel expects the masked positions.
    mask = None
    if attn_mask is not None:
        mask = (~attn_mask).expand(query.shape[1], -1).contiguous()
    return torch_npu.npu_fusion_attention(
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
        query.shape[2],
        "BSND",
        scale=query.shape[-1] ** -0.5,
        keep_prob=1.0,
        atten_mask=mask,
    )[0]


@contextmanager
def npu_ops(transformer):
    rope = transformer.pos_embed.forward

    @lru_cache(maxsize=16)
    def tables(shapes, length, device):
        frequencies = rope(list(shapes), device="cpu", max_txt_seq_len=length)
        return tuple(
            (
                t.real.contiguous().unsqueeze(1).to(device),
                t.imag.contiguous().unsqueeze(1).to(device),
            )
            for t in frequencies
        )

    def frequencies(video_fhw, *, max_txt_seq_len, device):
        return tables(tuple(video_fhw), int(max_txt_seq_len), device)

    with (
        patch.object(nucleus.SwiGLUExperts, "_run_experts_grouped_mm", project_experts),
        patch.object(nucleus, "_apply_rotary_emb_nucleus", rotate),
        patch.object(nucleus, "dispatch_attention_fn", attention),
        patch.object(transformer.pos_embed, "forward", frequencies),
    ):
        yield
