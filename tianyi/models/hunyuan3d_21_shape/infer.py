"""Reconstruct the untextured shape of an object with Hunyuan3D-2.1."""

from pathlib import Path

from hy3dshape import Hunyuan3DDiTFlowMatchingPipeline

from tianyi.models.hunyuan_shape import ShapeGenerator, run


def load_model():
    return ShapeGenerator(
        Hunyuan3DDiTFlowMatchingPipeline, Path(__file__).with_name("config.json")
    )


if __name__ == "__main__":
    run(load_model)
