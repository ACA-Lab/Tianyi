"""Accumulate SD 1.5 attention in the key-block order used on A100."""

import math

import torch

SELF_BLOCKS = {4096: 128, 1024: 64, 256: 64, 64: 32}


def cross_attention(scores, value):
    # The final 13 text tokens contribute before the first 64.
    left, right = scores.split(64, dim=-1)
    peak = right.amax(-1, keepdim=True)
    tail = (right - peak).exp()
    total = tail.sum(-1, keepdim=True)
    result = tail.half().float() @ value[..., 64:, :].float()

    maximum = torch.maximum(left.amax(-1, keepdim=True), peak)
    scale = (peak - maximum).exp()
    head = (left - maximum).exp()
    result = result * scale + head.half().float() @ value[..., :64, :].float()
    return (result / (total * scale + head.sum(-1, keepdim=True))).half()


def attention(query, key, value):
    scores = (query.float() @ key.float().transpose(-1, -2)) * (
        1 / math.sqrt(query.size(-1))
    )
    if key.size(-2) == 77 and query.size(-2) != 4096:
        return cross_attention(scores, value)

    width = 77 if key.size(-2) == 77 else SELF_BLOCKS[query.size(-2)]
    blocks = scores.unflatten(-1, (-1, width))
    peaks = blocks.amax(-1, keepdim=True)
    # Each block uses the largest logit from its own and all later blocks.
    offset = 1
    while offset < peaks.size(-2):
        merged = torch.maximum(peaks[..., :-offset, :], peaks[..., offset:, :])
        peaks = torch.cat((merged, peaks[..., -offset:, :]), dim=-2)
        offset *= 2
    weights = (blocks - peaks).exp()
    scale = (peaks - peaks.amax(-2, keepdim=True)).exp()
    total = (weights.sum(-1, keepdim=True) * scale).sum(-2)
    values = (weights.half().float() * scale).flatten(-2) @ value.float()
    return (values / total).half()


class AttentionProcessor:
    def __call__(
        self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None
    ):
        if attention_mask is not None:
            raise ValueError("Microscopic Diffusion expects unmasked U-Net attention")
        context = (
            hidden_states if encoder_hidden_states is None else encoder_hidden_states
        )

        def heads(x):
            return x.view(len(x), -1, attn.heads, x.size(-1) // attn.heads).transpose(
                1, 2
            )

        query = heads(attn.to_q(hidden_states))
        key = heads(attn.to_k(context))
        value = heads(attn.to_v(context))
        out = attention(query, key, value).transpose(1, 2).reshape_as(hidden_states)
        return attn.to_out[1](attn.to_out[0](out))
