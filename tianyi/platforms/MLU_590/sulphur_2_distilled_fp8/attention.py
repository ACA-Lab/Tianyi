"""Accumulate the audio and cross-modal attention products in FP32."""

from math import sqrt


def audio_attention(q, k, v, heads):
    def split(tensor):
        batch, length, _ = tensor.shape
        return tensor.reshape(batch, length, heads, -1).transpose(1, 2).float()

    query, key, value = map(split, (q, k, v))
    scores = (query @ key.transpose(-1, -2)) * (1 / sqrt(query.shape[-1]))
    output = scores.softmax(dim=-1) @ value
    return output.transpose(1, 2).reshape_as(q).to(q.dtype)
