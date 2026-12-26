"""Bound attention memory in the SkyReels 720P image-to-video worker."""

import sys
from runpy import run_path
from unittest.mock import patch

import torch
import torch.nn.functional as F

sdpa = F.scaled_dot_product_attention


def block_attention(q, k, v, *args, **kwargs):
    if (
        min(q.size(-2), k.size(-2)) < 1024
        or args
        or kwargs.get("attn_mask") is not None
        or kwargs.get("is_causal")
        or kwargs.get("dropout_p", 0)
    ):
        return sdpa(q, k, v, *args, **kwargs)

    # Each query still sees all keys and values in the video.
    return torch.cat([sdpa(part, k, v, **kwargs) for part in q.split(512, -2)], -2)


if __name__ == "__main__":
    torch.cuda.set_device(0)
    sys.modules["flash_attn"] = None
    sys.modules["flash_attn_interface"] = None
    with patch.object(F, "scaled_dot_product_attention", block_attention):
        run_path(
            "/opt/tianyi/skyreels-i2v-offload/generate_video.py", run_name="__main__"
        )
