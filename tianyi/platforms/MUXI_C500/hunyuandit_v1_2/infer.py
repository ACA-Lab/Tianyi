"""Generate images with HunyuanDiT v1.2 and its DDPM scheduler on MetaX C500."""

from pathlib import Path
from unittest.mock import patch

from diffusers.pipelines.hunyuandit import pipeline_hunyuandit
from diffusers.schedulers import scheduling_ddpm

from tianyi.models.hunyuandit_v1_2 import infer
from tianyi.platforms.MUXI_C500.proteus_v0_1.infer import draw_noise

if __name__ == "__main__":
    # DDPM consumes the same generator for the initial latent and every variance draw.
    with (
        patch.object(pipeline_hunyuandit, "randn_tensor", draw_noise),
        patch.object(scheduling_ddpm, "randn_tensor", draw_noise),
    ):
        infer.run_cli(
            infer.load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__
        )
