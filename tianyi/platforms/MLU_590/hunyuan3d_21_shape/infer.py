"""Generate a Hunyuan3D-2.1 mesh on MLU590."""

import sys

from tianyi.models.hunyuan_shape import run
from tianyi.platforms.MLU_590.hunyuan_shape import load_shape


def load_model():
    sys.modules["deepspeed"] = None
    from hy3dshape import Hunyuan3DDiTFlowMatchingPipeline

    return load_shape(Hunyuan3DDiTFlowMatchingPipeline, "hunyuan3d_21_shape")


if __name__ == "__main__":
    run(load_model)
