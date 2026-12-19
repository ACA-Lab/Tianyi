"""Generate images with Ideogram 4 FP8 on MetaX C500."""

import math
from pathlib import Path

import torch
from ideogram4.modeling_ideogram4 import Ideogram4Attention

from tianyi.models.ideogram4_native import run_cli
from tianyi.models.ideogram_4_fp8.infer import configure


def attention(q, k, v, attn_mask):
    # Tile queries only so each softmax covers the entire segment.
    keys = k.float().transpose(-1, -2)
    values = v.float()
    scale = 1 / math.sqrt(q.size(-1))
    output = torch.empty_like(q)
    for start in range(0, q.size(2), 256):
        rows = slice(start, start + 256)
        scores = (q[:, :, rows].float() @ keys) * scale
        scores.masked_fill_(~attn_mask[:, :, rows], -torch.inf)
        output[:, :, rows] = (scores.softmax(dim=-1) @ values).to(q.dtype)
    return output


def configure_c500(pipe, config, sampling):
    configure(pipe, config, sampling)
    for model in (pipe.conditional_transformer, pipe.unconditional_transformer):
        for layer in model.modules():
            if isinstance(layer, Ideogram4Attention):
                layer.attention = attention


if __name__ == "__main__":
    model = Path(__file__).resolve().parents[3] / "models/ideogram_4_fp8"
    run_cli(model / "config.json", __doc__, configure_c500)
