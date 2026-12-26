"""MagiHuman FP8 weights, local attention and paired audio/video noise."""

import math

import torch

from tianyi.platforms.MLU_590.modelscope_text_to_video.initial_noise import (
    initial_noise,
)


def fp8_to_bf16(weight):
    # MLU590 cannot cast E4M3 directly to BF16.
    return weight.detach().cpu().float().bfloat16().to(weight.device)


def latent_noise(seed, device, audio_frames, video_shape):
    audio = initial_noise(seed, "cpu", shape=(1, audio_frames, 64), dtype=torch.float32)
    # The 101 × 64 audio draw advances each CUDA Philox counter by one block.
    video = initial_noise(
        seed, "cpu", shape=video_shape, dtype=torch.float32, block_offset=1
    )
    return audio.to(device), video.to(device)


def attention(query, key, value, return_attn_probs=False):
    heads = query.shape[2] // key.shape[2]
    if heads > 1:
        key = key.repeat_interleave(heads, dim=2)
        value = value.repeat_interleave(heads, dim=2)

    q, k, v = (x.transpose(1, 2).float() for x in (query, key, value))
    scale = 1.0 / math.sqrt(query.shape[-1])
    output = value.new_empty((*query.shape[:3], value.shape[-1]))
    # The local attention windows are merged using their row log-sum-exp.
    lse = q.new_empty(q.shape[:3]) if return_attn_probs else None
    for start in range(0, query.shape[1], 64):
        rows = slice(start, start + 64)
        scores = torch.matmul(q[:, :, rows], k.transpose(-1, -2)) * scale
        if return_attn_probs:
            lse[:, :, rows] = torch.logsumexp(scores, dim=-1)
        result = torch.matmul(torch.softmax(scores, dim=-1), v)
        output[:, rows] = result.transpose(1, 2).to(value.dtype)
    if return_attn_probs:
        return output, lse, None
    return output
