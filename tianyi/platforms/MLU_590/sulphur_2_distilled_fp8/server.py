"""Use the LTX flow schedule with manual sigmas on MLU590."""

import sys

from tianyi.platforms.MLU_590.comfy_z_image_server import run


def prepare():
    from comfy.k_diffusion import sampling
    from comfy.model_sampling import CONST

    from tianyi.platforms.MLU_590.ltx_ancestral import install_sampler

    original = sampling.sigma_to_half_log_snr

    def half_log_snr(sigma, model_sampling):
        if sigma.device.type == "mlu" and isinstance(model_sampling, CONST):
            return (sigma / (1 - sigma)).log().neg()
        return original(sigma, model_sampling)

    sampling.sigma_to_half_log_snr = half_log_snr
    install_sampler()


if __name__ == "__main__":
    sys.modules["deepspeed"] = None
    run(prepare, convolution_tf32=False)
