"""Run the LTX-Video 0.9.7 spatial upsampler on MLU590."""

import os
import sys


def configure_runtime():
    os.environ["TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE"] = "0"
    # The LTX VAE and upsampler use native Torch operators.
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()


if __name__ == "__main__":
    configure_runtime()
    from tianyi.models.ltxv_spatial_upscaler.infer import main

    main(device="mlu:0")
