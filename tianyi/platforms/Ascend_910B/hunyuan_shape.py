"""Load Hunyuan3D flow matching on Ascend with a CPU noise generator."""

from contextlib import contextmanager
from functools import partial
from unittest.mock import patch

from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32


@contextmanager
def npu_pipeline():
    use_fp32()
    pipeline = Hunyuan3DDiTFlowMatchingPipeline
    load = partial(pipeline.from_pretrained, device="npu:0")
    with cpu_generator(), patch.object(pipeline, "from_pretrained", load):
        yield
