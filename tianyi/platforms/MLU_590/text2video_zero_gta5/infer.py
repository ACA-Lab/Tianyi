"""Generate four-frame Text2Video-Zero GTA5 clips on MLU590."""

from types import MethodType

import torch

from tianyi.platforms.MLU_590.text2video_zero import generate


def conv_with_bias(self, x):
    # Round to FP16 before adding the channel bias.
    return self._conv_forward(x, self.weight, None) + self.bias[None, :, None, None]


def separate_unet_bias(pipe):
    for layer in pipe.unet.modules():
        if type(layer) is torch.nn.Conv2d and layer.bias is not None:
            layer.forward = MethodType(conv_with_bias, layer)


if __name__ == "__main__":
    generate(
        "text2video_zero_gta5", __doc__, a100_noise=True, prepare=separate_unet_bias
    )
