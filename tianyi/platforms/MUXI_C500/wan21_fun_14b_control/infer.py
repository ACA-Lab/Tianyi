"""Generate Wan2.1-Fun-14B-Control videos from text on MetaX C500."""

import math
import os
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.utils.torch_utils import randn_tensor
from videox_fun.models.wan_text_encoder import GELU
from videox_fun.pipeline import pipeline_wan_fun_control

from tianyi.models.wan21_fun import generate, load_pipeline
from tianyi.models.wan21_fun_14b_control import infer
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def draw_noise(shape, *, generator, device, dtype):
    offset = generator.get_offset()
    noise = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
    values = normal(
        generator.initial_seed(), noise.numel(), start_offset=offset, positive_zero=True
    )
    return noise.copy_(torch.from_numpy(values).view_as(noise))


def gelu(x):
    # Keep the cubic term in BF16 on MACA.
    with torch.autocast(device_type=x.device.type, enabled=False):
        cubic = (x * x) * x
        return (
            0.5
            * x
            * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * cubic)))
        )


def project_patches(layer, inputs, output):
    # The patch kernel and stride are both (1, 2, 2).
    x = inputs[0]
    with torch.autocast(device_type=x.device.type, enabled=False):
        patches = x.unfold(3, 2, 2).unfold(4, 2, 2).permute(0, 2, 3, 4, 1, 5, 6)
        weight = layer.weight.flatten(1)
        rows = patches.reshape(-1, weight.shape[1])
        projected = torch.nn.functional.linear(rows, weight) + layer.bias
        batch, channels, frames, height, width = output.shape
        return (
            projected.view(batch, frames, height, width, channels)
            .movedim(-1, 1)
            .contiguous()
        )


def load_control(config):
    pipe = load_pipeline(config)
    for layer in pipe.text_encoder.modules():
        if isinstance(layer, GELU):
            layer.forward = gelu
    pipe.transformer.patch_embedding.register_forward_hook(project_patches)

    def generate_clip(prompt, **kwargs):
        # The last step can leave a cached residual for the next prompt.
        pipe.transformer.teacache.reset()
        return pipe(prompt, **kwargs)

    return generate_clip


if __name__ == "__main__":
    os.environ["VIDEOX_ATTENTION_TYPE"] = "FLASH_ATTENTION"
    with (
        patch.object(pipeline_wan_fun_control, "randn_tensor", draw_noise),
        patch("tianyi.models.wan21_fun.load_pipeline", load_control),
    ):
        generate(Path(infer.__file__).with_name("config.json"))
