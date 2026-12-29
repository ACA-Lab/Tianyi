import os
from contextlib import contextmanager
from unittest.mock import patch

from videox_fun.pipeline import pipeline_cogvideox_fun_inpaint

from tianyi.models import cogvideox_fun_inpaint
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sfu_noise


@contextmanager
def npu_sampling():
    use_fp32()
    with (
        patch.dict(os.environ, VIDEOX_ATTENTION_TYPE="SDPA"),
        patch.object(pipeline_cogvideox_fun_inpaint, "randn_tensor", sfu_noise),
    ):
        yield


def generate(config, *, image_conditioned):
    with npu_sampling():
        cogvideox_fun_inpaint.generate(
            config, image_conditioned=image_conditioned, device="npu:0"
        )
