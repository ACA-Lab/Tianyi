"""Generate assembly-style illustrations with Ikea Instructions SDXL LoRA."""

from pathlib import Path

import torch
from torch import nn

from tianyi.models.ikea_instructions_xl import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500._fp32_conv2d import use_fp32_conv2d


def load_pipeline(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    pipe = infer.load_pipeline(config)
    for name, layer in pipe.unet.named_modules():
        if (
            ".lora_A." in name
            and isinstance(layer, nn.Conv2d)
            and (layer.out_channels, layer.kernel_size) in ((16, (3, 3)), (32, (1, 1)))
            and layer.groups == 1
            and layer.padding_mode == "zeros"
        ):
            use_fp32_conv2d(layer)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
