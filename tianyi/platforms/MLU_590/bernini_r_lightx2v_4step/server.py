"""Run the two Bernini-R experts with Flash Attention and FP32 sampler scalars."""

import torch

from tianyi.platforms.MLU_590.comfy_wan_attention import enable_contiguous_attention
from tianyi.platforms.MLU_590.comfy_z_image_server import run


def prepare():
    from comfy import model_management
    from comfy.k_diffusion import sampling
    from comfy.model_sampling import CONST

    original = sampling.sigma_to_half_log_snr

    def half_log_snr(sigma, model_sampling):
        if sigma.device.type == "mlu" and isinstance(model_sampling, CONST):
            # The MLU backend lacks logit for zero-dimensional FP32 tensors.
            return (sigma / (torch.ones_like(sigma) - sigma)).log().neg()
        return original(sigma, model_sampling)

    sampling.sigma_to_half_log_snr = half_log_snr
    model_management.NUM_STREAMS = 2
    enable_contiguous_attention((40, 13 * 30 * 45, 128), flash_only=True)


if __name__ == "__main__":
    run(prepare)
