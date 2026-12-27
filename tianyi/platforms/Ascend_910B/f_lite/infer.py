"""Generate F-Lite images on Ascend 910B with model CPU offload."""

from functools import partial
from pathlib import Path

from tianyi.models.f_lite import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    config = Path(infer.__file__).with_name("config.json")
    with cpu_generator():
        run_cli(partial(infer.load_pipeline, device="npu:0"), config, __doc__)
