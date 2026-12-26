"""Adapt the log signal-to-noise ratio for ComfyUI flow samplers."""


def install_er_sde_cpu_schedule():
    from comfy.k_diffusion import sampling
    from comfy.model_sampling import CONST

    native_log_snr = sampling.sigma_to_half_log_snr

    def sigma_to_half_log_snr(sigma, model_sampling):
        if sigma.device.type == "mlu" and isinstance(model_sampling, CONST):
            return native_log_snr(sigma.cpu(), model_sampling).to(sigma.device)
        return native_log_snr(sigma, model_sampling)

    sampling.sigma_to_half_log_snr = sigma_to_half_log_snr


def install_mlu_logit():
    from comfy.k_diffusion import sampling
    from comfy.model_sampling import CONST

    original = sampling.sigma_to_half_log_snr

    def half_log_snr(sigma, model_sampling):
        if sigma.device.type == "mlu" and isinstance(model_sampling, CONST):
            return (sigma.log() - (-sigma).log1p()).neg()
        return original(sigma, model_sampling)

    sampling.sigma_to_half_log_snr = half_log_snr
