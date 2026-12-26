"""Reconstruct geometry from ordered RGB frames on MLU590."""

from tianyi.models.stream3r.infer import depth_maps, infer_scene, main
from tianyi.models.stream3r.infer import load_model as load
from tianyi.platforms.MLU_590.precision import set_precision

__all__ = ["depth_maps", "infer_scene", "load_model"]


def load_model():
    set_precision()
    return load("mlu:0")


if __name__ == "__main__":
    set_precision()
    main("mlu:0")
