"""Generate images with PixelCascade128 on MetaX C500."""

from types import MethodType

import torch
from torch.nn.functional import conv2d

from tianyi.models.pixelcascade128.infer import main


def conv2d_fp32(conv, value):
    bias = None if conv.bias is None else conv.bias.float()
    with torch.backends.cudnn.flags(
        enabled=True, benchmark=False, deterministic=False, allow_tf32=False
    ):
        output = conv2d(
            value.float(),
            conv.weight.float(),
            bias,
            conv.stride,
            conv.padding,
            conv.dilation,
            conv.groups,
        )
    return output.to(value.dtype)


def adapt_prior(prior):
    # The C500 BF16 kernel for this 1 × 1 convolution varies between calls.
    conv = prior.clf[1]
    conv.forward = MethodType(conv2d_fp32, conv)


if __name__ == "__main__":
    main(adapt_prior=adapt_prior)
