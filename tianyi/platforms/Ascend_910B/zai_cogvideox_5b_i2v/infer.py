"""Animate a still image with CogVideoX-5B on Ascend 910B."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers import CogVideoXImageToVideoPipeline
from diffusers.models.autoencoders import vae
from diffusers.pipelines.cogvideo import pipeline_cogvideox_image2video

from tianyi.models.zai_cogvideox_5b_i2v import infer
from tianyi.platforms.Ascend_910B.cogvideox import load_on_ascend
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sfu_noise

if __name__ == "__main__":
    use_fp32()
    torch.set_num_threads(4)
    config = Path(infer.__file__).with_name("config.json")
    load = partial(load_on_ascend, pipeline_class=CogVideoXImageToVideoPipeline)
    # Sampling the image posterior consumes the first Philox block.
    video_noise = partial(sfu_noise, counter=1)
    with (
        patch.object(vae, "randn_tensor", sfu_noise),
        patch.object(pipeline_cogvideox_image2video, "randn_tensor", video_noise),
    ):
        infer.run_cli(
            load,
            config,
            device="npu:0",
            generator_device="npu:0",
            image_conditioned=True,
        )
