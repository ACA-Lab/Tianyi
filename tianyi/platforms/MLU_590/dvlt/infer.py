"""Estimate depths, points and cameras with DVLT on MLU590."""

from tianyi.models.dvlt.infer import depth_maps, infer_scene, main
from tianyi.models.dvlt.infer import load_model as load
from tianyi.platforms.MLU_590.precision import set_precision

__all__ = ["depth_maps", "infer_scene", "load_model"]


def load_model():
    set_precision()
    return load()


if __name__ == "__main__":
    set_precision()
    main()
