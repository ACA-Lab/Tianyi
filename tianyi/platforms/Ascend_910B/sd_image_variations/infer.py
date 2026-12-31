from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.sd_image_variations import infer
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    with cpu_generator():
        run_cli(
            partial(infer.load_pipeline, device="npu:0"),
            infer.generate,
            Path(infer.__file__).with_name("config.json"),
            infer.__doc__,
            prompt_required=False,
        )
