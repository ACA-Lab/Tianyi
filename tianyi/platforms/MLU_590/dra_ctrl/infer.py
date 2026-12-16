"""Transfer an image style with DRA-Ctrl on MLU590."""

from functools import partial
from math import prod

import torch

from tianyi.models.dra_ctrl.infer import run
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def draw_noise(shape, generator, device, dtype):
    values, _ = normal_noise(generator.initial_seed(), prod(shape))
    # The DRA-Ctrl run normalized signed zeros before transferring the noise.
    values += 0.0
    return torch.from_numpy(values).reshape(shape).to(device=device, dtype=dtype)


def convolve(layer, value):
    # Round the 3D convolution to BF16 before adding the channel bias.
    output = layer._conv_forward(value, layer.weight, None)
    return output + layer.bias.view(1, -1, 1, 1, 1)


def initialize(base):
    import gradio_app_hf as app
    from pipelines import pipeline_hunyuan_video_i2v

    app.init_basemodel("No_Optimization", i2v_model_root=base)
    pipeline_hunyuan_video_i2v.randn_tensor = draw_noise
    for layer in app.pipe.vae.modules():
        if isinstance(layer, torch.nn.Conv3d) and layer.bias is not None:
            layer.forward = partial(convolve, layer)
    # PEFT creates the adapter parameters in FP32 before the task weights load.
    for name, parameter in app.pipe.transformer.named_parameters():
        if "lora_" in name:
            parameter.data = parameter.data.to(torch.bfloat16)


if __name__ == "__main__":
    prepare_runtime()
    run(initialize)
