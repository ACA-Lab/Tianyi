"""Run the native LTX schedule with FP32 rotary frequencies on MLU590."""

import sys

from tianyi.platforms.MLU_590.comfy_krea import install_mlu_logit
from tianyi.platforms.MLU_590.comfy_z_image_server import run


def prepare():
    from tianyi.platforms.MLU_590.ltx_ancestral import install_sampler

    install_mlu_logit()
    install_sampler()


if __name__ == "__main__":
    sys.modules["deepspeed"] = None
    run(prepare, convolution_tf32=True)
