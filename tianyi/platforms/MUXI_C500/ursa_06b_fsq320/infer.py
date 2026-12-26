"""Generate video with URSA-0.6B-FSQ320 on MetaX C500."""

import math
import sys
from pathlib import Path

import torch
from flash_attn import flash_attn_func

from tianyi.models.video_diffusion import run_cli


def unmasked_attention(query, key, value):
    output = flash_attn_func(
        query.transpose(1, 2).contiguous(),
        key.transpose(1, 2).contiguous(),
        value.transpose(1, 2).contiguous(),
        dropout_p=0.0,
        softmax_scale=1 / math.sqrt(query.shape[-1]),
        causal=False,
    )
    return output.transpose(1, 2)


def swiglu_forward(x, y):
    xf, yf = x.float(), y.float()
    return (xf * yf / (1.0 + torch.exp(-xf))).to(x.dtype)


def main():
    # Keep the upstream fallbacks for optional imports outside the attention call.
    sys.modules.update(deepspeed=None, flash_attn=None)
    from diffnext.models import flash_attention
    from diffnext.models.text_encoders import qwen3

    from tianyi.models.ursa import load_ursa

    qwen3.muxi_long_ursa_fa2 = unmasked_attention
    flash_attention.swiglu_fwd = swiglu_forward
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True

    config = Path(__file__).resolve().parents[3] / "models/ursa_06b_fsq320/config.json"
    run_cli(load_ursa, config)


if __name__ == "__main__":
    main()
