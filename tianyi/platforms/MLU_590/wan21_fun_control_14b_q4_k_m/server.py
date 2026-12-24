"""Run Wan control attention in 128-query blocks on MLU590."""

import os
import runpy
from pathlib import Path

import torch
import torch_mlu  # noqa: F401

from tianyi.platforms.MLU_590.comfy_unipc import install, solve_on_cpu
from tianyi.platforms.MLU_590.self_forcing import enable_reflection_pad


def control_attention(attention):
    def apply(q, k, v, *args, **kwargs):
        mask = args[0] if args else kwargs.get("attn_mask")
        if (
            mask is not None
            or q.device.type != "mlu"
            or q.dtype != torch.float16
            or q.shape != k.shape
            or q.shape != v.shape
            or q.shape[1:] != (40, 20280, 128)
        ):
            return attention(q, k, v, *args, **kwargs)
        # Split queries only. Every token still attends to the full control clip.
        out = torch.empty_like(q)
        for start in range(0, q.size(-2), 128):
            rows = slice(start, start + 128)
            out[..., rows, :] = attention(q[..., rows, :], k, v, *args, **kwargs)
        return out

    return apply


if __name__ == "__main__":
    from comfy import options

    options.enable_args_parsing()
    enable_reflection_pad()
    install(solve_on_cpu)
    from comfy import ops

    ops.scaled_dot_product_attention = control_attention(
        ops.scaled_dot_product_attention
    )
    runpy.run_path(
        str(Path(os.environ["TIANYI_COMFY_ROOT"]) / "main.py"), run_name="__main__"
    )
