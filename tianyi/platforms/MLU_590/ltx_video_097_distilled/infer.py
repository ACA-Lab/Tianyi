"""Generate a 121-frame video with LTX-Video 0.9.7 Distilled on MLU590."""

import hashlib
import math
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

from tianyi.platforms.MLU_590.a100_noise import cache_directory
from tianyi.platforms.MLU_590.ltx_video_097_distilled.projections import (
    prepare_text_encoder,
    prepare_transformer,
)
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.self_forcing import enable_reflection_pad
from tianyi.platforms.MLU_590.timestep_embedding import timestep_frequencies


def prepare_embeddings(model):
    time = timestep_frequencies(256)
    data = (cache_directory() / "ltxv4096.f32").read_bytes()
    if (
        hashlib.sha256(data).hexdigest()
        != "1a774836324c20131276748c647fd4bb9f0be5303e1e7d9f29b8b23ef678a3c4"
    ):
        raise ValueError("Rebuild the rotary table with scripts.build_mlu590_sincos")
    grid = torch.frombuffer(bytearray(data), dtype=torch.float32)
    rope = model.rope

    def time_embedding(x):
        angles = x.float()[:, None] * time.to(x.device)
        return torch.cat((angles.cos(), angles.sin()), dim=-1)

    def position(
        hidden_states,
        num_frames=None,
        height=None,
        width=None,
        rope_interpolation_scale=None,
        video_coords=None,
    ):
        coords = video_coords.cpu()
        axes = torch.stack(
            (
                coords[:, 0] / rope.base_num_frames,
                coords[:, 1] / rope.base_height,
                coords[:, 2] / rope.base_width,
            ),
            dim=-1,
        )
        angles = (grid * (axes.unsqueeze(-1) * 2 - 1)).transpose(-1, -2).flatten(2)

        def pairs(values, fill):
            padded = F.pad(values.repeat_interleave(2, dim=-1), (4, 0), value=fill)
            return padded.to(hidden_states.device)

        return pairs(angles.cos(), 1.0), pairs(angles.sin(), 0.0)

    model.time_embed.emb.time_proj.forward = time_embedding
    rope.forward = position


def attention(query, key, value, *, attn_mask=None, **kwargs):
    """Accumulate the first block's softmax in reverse tiles of 64 keys."""
    q, k, v = (x.transpose(1, 2).contiguous().float() for x in (query, key, value))
    scale = 1 / math.sqrt(q.size(-1))
    last = None
    for start in range(k.size(2) - 64, -1, -64):
        tile = slice(start, start + 64)
        scores = torch.matmul(q, k[:, :, tile].transpose(-2, -1)) * scale
        if attn_mask is not None:
            scores.add_(attn_mask[..., tile].float())
        peak = scores.amax(-1, keepdim=True)
        if last is not None:
            peak = torch.maximum(peak, last)
            rescale = (last - peak).exp()
        weights = scores.sub_(peak).exp_()
        mass = weights.sum(-1, keepdim=True)
        weighted = torch.matmul(weights.bfloat16().float(), v[:, :, tile])
        if last is None:
            numerator, denominator = weighted, mass
        else:
            numerator.mul_(rescale).add_(weighted)
            denominator.mul_(rescale).add_(mass)
        last = peak
    return numerator.div_(denominator).bfloat16().transpose(1, 2).contiguous()


def prepare(pipe):
    from diffusers.models.transformers import transformer_ltx

    enable_reflection_pad()
    prepare_text_encoder(pipe.text_encoder)
    prepare_transformer(pipe.transformer)
    prepare_embeddings(pipe.transformer)
    first = pipe.transformer.transformer_blocks[0]
    forward = first.forward

    def first_block(*args, **kwargs):
        with patch.object(transformer_ltx, "dispatch_attention_fn", attention):
            return forward(*args, **kwargs)

    first.forward = first_block


if __name__ == "__main__":
    prepare_runtime()
    from tianyi.models.ltx_spatial_upsample import run_cli

    config = (
        Path(__file__).resolve().parents[3]
        / "models/ltx_video_097_distilled/config.json"
    )
    run_cli(config, __doc__, device="mlu:0", prepare=prepare)
