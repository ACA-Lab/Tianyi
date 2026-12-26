"""Use sequence-major flash attention for HunyuanVideo 1.5 on MLU590."""

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from tianyi.platforms.MLU_590.comfy_z_image_server import run
from tianyi.platforms.MLU_590.scail_attention import load_eager_kitchen

IMAGE_TOKENS = 31 * 45 * 80


def sequence_major(tensor):
    return tensor.transpose(1, 2).contiguous().transpose(1, 2)


def prepare():
    # The VAE uses torch_mlu Triton kernels for 3D replication padding.
    load_eager_kitchen()
    from comfy import ops

    original = ops.scaled_dot_product_attention

    def attention(query, key, value, *args, **kwargs):
        mask = args[0] if args else kwargs.get("attn_mask")
        if (
            mask is None
            and query.device.type == "mlu"
            and query.dtype == key.dtype == value.dtype == torch.float16
            and query.shape == key.shape == value.shape
            and query.ndim == 4
            and query.shape[:2] == (1, 16)
            and query.shape[2] > IMAGE_TOKENS
            and query.shape[3] == 128
        ):
            # RoPE interleaves heads in Q and K. Flash attention needs the same layout for V.
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                return original(
                    sequence_major(query),
                    sequence_major(key),
                    sequence_major(value),
                    *args,
                    **kwargs,
                )
        return original(query, key, value, *args, **kwargs)

    ops.scaled_dot_product_attention = attention


if __name__ == "__main__":
    run(prepare)
