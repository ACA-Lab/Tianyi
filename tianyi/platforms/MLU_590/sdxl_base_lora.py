"""Run SDXL 1.0 LoRAs with the A100 base weights on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    sys.modules.update(
        apex=None,
        bitsandbytes=None,
        deepspeed=None,
        transformer_engine=None,
        xformers=None,
    )
    import torch

    from tianyi.models.diffusion_lora import load_lora_pipeline
    from tianyi.platforms.MLU_590.precision import set_precision

    torch.set_num_threads(4)
    set_precision()
    pipe = load_lora_pipeline(config, device="mlu:0")
    if "lora_scale" in config:
        pipe.set_adapters(
            pipe.get_active_adapters(), adapter_weights=[config["lora_scale"]]
        )
    return pipe


def run(model, description):
    config = Path(__file__).resolve().parents[2] / "models" / model / "config.json"
    run_cli(load_pipeline, config, description)


def load_with_fp16_unet(config):
    return apply_fp16_unet(load_pipeline(config))


def apply_fp16_unet(pipe, *, native_norm=False):
    from types import MethodType

    import torch

    from tianyi.platforms.MLU_590.group_norm import use_fp16_group_norm
    from tianyi.platforms.MLU_590.sd_fp16 import convolution

    use_fp16_group_norm(pipe.unet, native=native_norm)
    # SDXL decodes in FP32. Only the UNet needs FP16 rounding before bias.
    for layer in pipe.unet.modules():
        if isinstance(layer, torch.nn.Conv2d) and layer.bias is not None:
            layer.forward = MethodType(convolution, layer)
    return pipe
