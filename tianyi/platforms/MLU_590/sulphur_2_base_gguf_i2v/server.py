"""Use the LTX ancestral sampler and BF16 normalization on MLU590."""

import sys

from tianyi.platforms.MLU_590.comfy_z_image_server import run


def prepare():
    from comfy.k_diffusion import sampling
    from comfy.model_sampling import CONST

    from tianyi.platforms.MLU_590.ltx_ancestral import install_sampler
    from tianyi.platforms.MLU_590.ltx_rms_norm import install_bf16_rms_norm

    from . import sageattention

    sys.modules["sageattention"] = sageattention
    original = sampling.sigma_to_half_log_snr

    def half_log_snr(sigma, model_sampling):
        if sigma.device.type == "mlu" and isinstance(model_sampling, CONST):
            return sigma.cpu().logit().neg().to(sigma.device)
        return original(sigma, model_sampling)

    sampling.sigma_to_half_log_snr = half_log_snr
    install_bf16_rms_norm()
    install_sampler()


if __name__ == "__main__":
    sys.modules["deepspeed"] = None
    run(prepare)
