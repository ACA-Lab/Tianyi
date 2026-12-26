"""Match the Euler ancestral and LCM noise streams in the two-stage graph."""

from comfy.k_diffusion import sampling
from comfy.model_sampling import CONST

from tianyi.platforms.MLU_590.ltx_ancestral import install_sampler

half_log_snr = sampling.sigma_to_half_log_snr


def sigma_to_half_log_snr(sigma, model_sampling):
    if sigma.device.type == "mlu" and isinstance(model_sampling, CONST):
        # MLU lacks logit for this scalar schedule.
        return (sigma.log() - (-sigma).log1p()).neg()
    return half_log_snr(sigma, model_sampling)


sampling.sigma_to_half_log_snr = sigma_to_half_log_snr
install_sampler()
install_sampler(name="sample_lcm")

NODE_CLASS_MAPPINGS = {}
