"""Use Flash Attention for the full Wan 1.3B video grid."""

import torch

from tianyi.platforms.MLU_590.comfy_wan_attention import enable_contiguous_attention
from tianyi.platforms.MLU_590.comfy_z_image_server import run


def prepare():
    import comfy.model_management as management

    supports_fp64 = management.supports_fp64

    def has_fp64(device=None):
        if device is not None and torch.device(device).type == "mlu":
            return False
        return supports_fp64(device)

    management.supports_fp64 = has_fp64
    # The VAE compresses 81 frames to 21, with 30 × 52 patches per frame.
    enable_contiguous_attention((12, 21 * 30 * 52, 128), flash_only=True)


if __name__ == "__main__":
    run(prepare)
