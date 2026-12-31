"""Generate images with Boogu Image 0.1 Base on Ascend 910B."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

from boogu.pipelines.boogu import pipeline_boogu

from tianyi.models.boogu_image import load_pipeline
from tianyi.models.boogu_image_01_base import infer
from tianyi.models.text_to_image import generate_image
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import draw_noise


def generate(pipe, prompt, **sampling):
    sampling["generator_device"] = "cpu"
    return generate_image(pipe, prompt, **sampling)


if __name__ == "__main__":
    use_fp32()
    config = Path(infer.__file__).with_name("config.json")
    load = partial(
        load_pipeline,
        pipeline_class=pipeline_boogu.BooguImagePipeline,
        prompt_list=False,
        device="npu:0",
    )
    with patch.object(pipeline_boogu, "randn_tensor", draw_noise):
        infer.run_cli(load, config, __doc__, generate=generate)
