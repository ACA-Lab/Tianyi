"""Upscale RGB images 4× with Jasper FLUX ControlNet on MLU590."""

from functools import partial

from tianyi.models.jasper_flux_upscaler import infer
from tianyi.platforms.MLU_590.precision import set_precision


def load_model():
    set_precision()
    return infer.load_model(offload_device="mlu:0")


upscale = partial(infer.upscale, device="mlu:0")


if __name__ == "__main__":
    set_precision()
    infer.main(offload_device="mlu:0", device="mlu:0")
