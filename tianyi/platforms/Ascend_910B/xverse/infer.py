"""Generate images with XVerse and CPU module offload."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.pipelines.flux import pipeline_flux

from tianyi.models.text_to_image import run_cli
from tianyi.models.xverse import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.flux_controlnet import draw

if __name__ == "__main__":
    use_fp32()
    with (
        torch.inference_mode(),
        patch.object(pipeline_flux, "randn_tensor", partial(draw, counter=0)),
    ):
        run_cli(
            infer.load_pipeline,
            Path(infer.__file__).with_name("config.json"),
            __doc__,
            generate=partial(infer.generate, device="npu:0"),
        )
