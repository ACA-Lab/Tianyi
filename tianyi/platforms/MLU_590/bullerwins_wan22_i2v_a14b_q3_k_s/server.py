"""Start the two-expert Wan2.2 workflow on MLU590."""

import torch
from torch.nn import functional as F

from tianyi.platforms.MLU_590.comfy_unipc import install, solve_on_cpu
from tianyi.platforms.MLU_590.comfy_z_image_server import run


def prepare_wan():
    original_attention = F.scaled_dot_product_attention

    def attention(query, key, value, *args, **kwargs):
        mask = kwargs.get("attn_mask", args[0] if args else None)
        if (
            mask is None
            and query.device.type == key.device.type == value.device.type == "mlu"
            and query.dtype == key.dtype == value.dtype
            and query.dtype in (torch.float16, torch.bfloat16)
            and query.ndim == key.ndim == value.ndim == 4
            and query.shape[-2] == key.shape[-2] == value.shape[-2] > 4096
            and any(tensor.stride(-1) != 1 for tensor in (query, key, value))
        ):
            with torch.backends.mlu.sdp_kernel(
                enable_flash=True,
                enable_math=False,
                enable_mem_efficient=True,
                enable_cudnn=False,
            ):
                return original_attention(
                    query.contiguous(),
                    key.contiguous(),
                    value.contiguous(),
                    *args,
                    **kwargs,
                )
        return original_attention(query, key, value, *args, **kwargs)

    F.scaled_dot_product_attention = attention
    install(solve_on_cpu)


if __name__ == "__main__":
    run(prepare_wan)
