"""Estimate depths, points and cameras with HunyuanWorld-Mirror on MLU590."""

from tianyi.models.hunyuanworld_mirror.infer import depth_maps, infer_scene, main
from tianyi.models.hunyuanworld_mirror.infer import load_model as load
from tianyi.platforms.MLU_590.precision import set_precision

__all__ = ["depth_maps", "infer_scene", "load_model"]


def load_model():
    set_precision()
    return load("mlu:0")


if __name__ == "__main__":
    set_precision()
    main("mlu:0")
