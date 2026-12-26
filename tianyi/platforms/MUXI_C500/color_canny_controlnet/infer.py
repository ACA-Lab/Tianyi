"""Apply Color-Canny ControlNet to an RGB photo on MetaX C500."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from diffusers.pipelines.controlnet import pipeline_controlnet

from tianyi.models.color_canny_controlnet import infer
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def draw_latents(shape, *, generator, device, dtype, **kwargs):
    # Match the A100 generator before UniPC takes its first step.
    values = normal(generator.initial_seed(), int(np.prod(shape)))
    return torch.from_numpy(values.astype(np.float16)).reshape(shape).to(device, dtype)


if __name__ == "__main__":
    with patch.object(pipeline_controlnet, "randn_tensor", draw_latents):
        infer.run_cli(
            infer.load_pipeline,
            infer.generate,
            Path(infer.__file__).with_name("config.json"),
            __doc__,
        )
