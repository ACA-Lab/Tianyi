"""Match the PyTorch 2.6 RMSNorm used by HunyuanVideo attention."""

import sys

import torch
from torch.nn import functional as F

from tianyi.platforms.MLU_590.comfy_z_image_server import run


def prepare():
    native = F.rms_norm

    def rms_norm(input, normalized_shape, weight=None, eps=None):
        if (
            input.device.type != "mlu"
            or input.dtype != torch.bfloat16
            or normalized_shape not in (128, (128,), [128])
            or eps is not None
        ):
            return native(input, normalized_shape, weight, eps)
        # Use BF16 epsilon and round the normalized values before scaling.
        x = input.float()
        variance = x.square().mean(-1, keepdim=True)
        y = (x * torch.rsqrt(variance + torch.finfo(input.dtype).eps)).to(input.dtype)
        return y if weight is None else y * weight

    F.rms_norm = rms_norm


if __name__ == "__main__":
    sys.modules["deepspeed"] = None
    run(prepare, convolution_tf32=False)
