"""Use the LTX GGUF sampler and VAE padding on MLU590."""

import torch
from comfy.k_diffusion import sampling
from comfy.model_sampling import CONST

from tianyi.platforms.MLU_590.ltx_ancestral import install_sampler
from tianyi.platforms.MLU_590.self_forcing import enable_reflection_pad

half_log_snr = sampling.sigma_to_half_log_snr


def sigma_to_half_log_snr(sigma, model_sampling):
    if sigma.device.type == "mlu" and isinstance(model_sampling, CONST):
        return torch.log(sigma / (1 - sigma)).neg()
    return half_log_snr(sigma, model_sampling)


sampling.sigma_to_half_log_snr = sigma_to_half_log_snr
enable_reflection_pad()
install_sampler()

NODE_CLASS_MAPPINGS = {}
