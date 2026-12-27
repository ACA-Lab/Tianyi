"""Upscale an image with the v5 or diftune InvSR predictor on Ascend 910B."""

from functools import partial

from tianyi.models.invsr import infer
from tianyi.platforms.Ascend_910B.device import use_fp32

upscale = partial(infer.upscale, device="npu:0")


def load_model(variant):
    use_fp32()
    return infer.load_model(variant)


if __name__ == "__main__":
    infer.main(load=load_model, restore=upscale)
