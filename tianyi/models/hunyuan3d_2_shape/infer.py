"""Reconstruct the untextured shape of an object with Hunyuan3D-2."""

from pathlib import Path

from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

from tianyi.models.hunyuan_shape import ShapeGenerator, run


def load_model(pipeline_type=Hunyuan3DDiTFlowMatchingPipeline):
    return ShapeGenerator(pipeline_type, Path(__file__).with_name("config.json"))


if __name__ == "__main__":
    run(load_model)
