"""Generate a Kukicha image with DDIM on MLU590."""

from pathlib import Path
from types import MethodType

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.group_norm import use_centered_group_norm
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.sdxl_philox import generate


def conv_with_bias(self, x):
    # Round the convolution to FP16 before adding the channel bias.
    return self._conv_forward(x, self.weight, None) + self.bias[None, :, None, None]


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.kukicha.infer import load_pipeline as load_kukicha

    torch.set_num_threads(4)
    pipe = load_kukicha(config, device="mlu:0")
    use_centered_group_norm(pipe.unet)
    for module in pipe.unet.modules():
        if type(module) is torch.nn.Conv2d and module.bias is not None:
            module.forward = MethodType(conv_with_bias, module)
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).resolve().parents[3] / "models/kukicha/config.json",
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )
