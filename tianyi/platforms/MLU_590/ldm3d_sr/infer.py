"""Upscale an RGB image and its depth map with LDM3D-SR on MLU590."""

from tianyi.models.ldm3d_sr import infer
from tianyi.platforms.MLU_590.precision import set_precision


def load_model():
    set_precision()
    return infer.load_model(device="mlu:0")


if __name__ == "__main__":
    infer.main(load_model)
