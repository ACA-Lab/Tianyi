"""Run the native ER-SDE schedule helper with CPU logit on MLU590."""


def install_er_sde_cpu_schedule():
    from comfy import model_sampling
    from comfy.k_diffusion import sampling

    native_log_snr = sampling.sigma_to_half_log_snr

    def sigma_to_half_log_snr(sigma, model):
        if sigma.device.type == "mlu" and isinstance(model, model_sampling.CONST):
            return native_log_snr(sigma.cpu(), model).to(sigma.device)
        return native_log_snr(sigma, model)

    sampling.sigma_to_half_log_snr = sigma_to_half_log_snr
