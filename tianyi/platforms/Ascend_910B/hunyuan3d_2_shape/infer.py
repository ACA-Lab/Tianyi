"""Reconstruct an untextured Hunyuan3D-2 mesh on Ascend 910B."""

from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

from tianyi.models.hunyuan3d_2_shape import infer
from tianyi.models.hunyuan_shape import run
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.hunyuan_shape import ShapePipelineMixin


class ShapePipeline(ShapePipelineMixin, Hunyuan3DDiTFlowMatchingPipeline):
    """Hunyuan3D-2 single-view pipeline for Ascend."""


def load_model():
    use_fp32()
    return infer.load_model(ShapePipeline)


if __name__ == "__main__":
    run(load_model)
