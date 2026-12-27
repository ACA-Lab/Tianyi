"""Apply the Klein Base 9B distillation LoRA to a single RGB reference."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

from diffusers.pipelines.flux2 import pipeline_flux2_klein

from tianyi.models.image_to_image import run_cli
from tianyi.models.klein_base_9b_distill_lora import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.klein import load
from tianyi.platforms.Ascend_910B.noise import sfu_noise

if __name__ == "__main__":
    use_fp32()
    config = Path(infer.__file__).with_name("config.json")
    with patch.object(pipeline_flux2_klein, "randn_tensor", sfu_noise):
        run_cli(
            partial(load, loader=infer.load_pipeline),
            partial(infer.edit, generator_device="npu:0"),
            config,
            __doc__,
        )
