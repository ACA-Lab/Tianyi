"""Evaluate the logit for ComfyUI flow samplers on CPU."""


def install_er_sde_cpu_schedule():
    from comfy.k_diffusion import sampling
    from comfy.model_sampling import CONST

    native_log_snr = sampling.sigma_to_half_log_snr

    def sigma_to_half_log_snr(sigma, model_sampling):
        if sigma.device.type == "mlu" and isinstance(model_sampling, CONST):
            return native_log_snr(sigma.cpu(), model_sampling).to(sigma.device)
        return native_log_snr(sigma, model_sampling)

    sampling.sigma_to_half_log_snr = sigma_to_half_log_snr
