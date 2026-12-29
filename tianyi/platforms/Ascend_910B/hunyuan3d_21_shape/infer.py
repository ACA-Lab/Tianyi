"""Reconstruct an untextured Hunyuan3D-2.1 mesh on Ascend 910B."""

from pathlib import Path

from hy3dshape import Hunyuan3DDiTFlowMatchingPipeline

from tianyi.models.hunyuan3d_21_shape import infer
from tianyi.models.hunyuan_shape import ShapeGenerator, run
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.hunyuan_shape import ShapePipelineMixin


class ShapePipeline(ShapePipelineMixin, Hunyuan3DDiTFlowMatchingPipeline):
    """Hunyuan3D-2.1 single-view pipeline for Ascend."""


def load_model():
    use_fp32()
    return ShapeGenerator(ShapePipeline, Path(infer.__file__).with_name("config.json"))


if __name__ == "__main__":
    run(load_model)
