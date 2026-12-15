"""Fill a source image with OneReward on MetaX C500."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import peft.tuners.lora.model as lora
from torch import nn
from torch.nn import functional as F

from tianyi.models import onereward_fill
from tianyi.models.image_to_image import run_cli
from tianyi.models.onereward import infer
from tianyi.platforms.MUXI_C500._clip_attention import use_rounded_clip_weights


def _conv_then_bias(layer, x):
    # Round the convolution to BF16 before adding the channel bias.
    output = F.conv2d(
        x, layer.weight, None, layer.stride, layer.padding, layer.dilation, layer.groups
    )
    return output + layer.bias.view(1, -1, 1, 1)


def _use_fp32_attention(encoder):
    forward = encoder.forward
    sdpa = F.scaled_dot_product_attention

    def attention(q, k, v, *args, **kwargs):
        return sdpa(q.float(), k.float(), v.float(), *args, **kwargs).to(q.dtype)

    def encode(*args, **kwargs):
        with patch.object(F, "scaled_dot_product_attention", attention):
            return forward(*args, **kwargs)

    encoder.forward = encode


def load_pipeline(config):
    pipe = onereward_fill.load_pipeline(config)
    use_rounded_clip_weights(pipe.text_encoder.encoder)
    encoder = pipe.vae.encoder
    fp8 = "filename" in config["transformer"]
    for layer in encoder.modules():
        if isinstance(layer, nn.Conv2d) and layer.bias is not None:
            if fp8 or layer.kernel_size == (3, 3):
                layer.forward = partial(_conv_then_bias, layer)
    if not fp8:
        _use_fp32_attention(encoder)
    return pipe


def run(config_path, description):
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    run_cli(load_pipeline, onereward_fill.edit, config_path, description)


if __name__ == "__main__":
    run(Path(infer.__file__).with_name("config.json"), __doc__)
