"""Predict multi-view depth on MLU590."""

from tianyi.models.omnivggt import infer
from tianyi.models.omnivggt.infer import depth_maps as depth_maps
from tianyi.models.omnivggt.infer import infer_scene as infer_scene
from tianyi.platforms.MLU_590.precision import set_precision


def load_model():
    set_precision()
    return infer.load_model(device="mlu:0")


if __name__ == "__main__":
    set_precision()
    infer.main(device="mlu:0")
