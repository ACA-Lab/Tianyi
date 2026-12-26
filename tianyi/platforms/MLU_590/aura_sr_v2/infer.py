"""Upscale an RGB image with AuraSR v2 on MLU590."""

from tianyi.models.aura_sr_v2 import infer
from tianyi.models.aura_sr_v2.infer import upscale
from tianyi.platforms.MLU_590.precision import set_precision

__all__ = ["load_model", "upscale"]


def load_model():
    set_precision()
    return infer.load_model("mlu:0")


if __name__ == "__main__":
    infer.main(load_model)
