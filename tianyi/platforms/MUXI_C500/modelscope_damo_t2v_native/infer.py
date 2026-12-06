"""Generate videos with the native ModelScope pipeline on MetaX C500."""

import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from pytorch_lightning.callbacks import ModelCheckpoint
from torch.nn import Conv1d, Conv3d
from torch.nn import functional as F

from tianyi.models.modelscope_damo_t2v_native import infer
from tianyi.models.modelscope_t2v_native import generate_videos
from tianyi.models.video_diffusion import read_requests


def convolution_forward(conv):
    weight = conv.weight.detach().half().float().flatten(1).contiguous()
    bias = None if conv.bias is None else conv.bias.detach().half().float()

    def forward(value):
        # These convolutions keep FP16 operands and outputs, with an FP32 product.
        with torch.autocast(device_type=value.device.type, enabled=False):
            x = value.half().float()
            if isinstance(conv, Conv1d):
                x = x.transpose(1, 2).contiguous()
                return F.linear(x, weight, bias).transpose(1, 2).contiguous().half()
            if isinstance(conv, Conv3d):
                x = F.pad(x, (0, 0, 0, 0, 1, 1)).unfold(2, 3, 1)
                x = x.permute(0, 2, 3, 4, 1, 5).flatten(-2).contiguous()
                return (
                    F.linear(x, weight, bias).permute(0, 4, 1, 2, 3).contiguous().half()
                )

            x = F.unfold(
                x,
                conv.kernel_size,
                dilation=conv.dilation,
                padding=conv.padding,
                stride=conv.stride,
            )
            output = F.linear(x.transpose(1, 2).contiguous(), weight, bias)
            height, width = [
                (size + 2 * padding - dilation * (kernel - 1) - 1) // stride + 1
                for size, padding, dilation, kernel, stride in zip(
                    value.shape[-2:],
                    conv.padding,
                    conv.dilation,
                    conv.kernel_size,
                    conv.stride,
                )
            ]
            return (
                output.transpose(1, 2)
                .reshape(value.size(0), conv.out_channels, height, width)
                .contiguous()
                .half()
            )

    return forward


def configure_pipeline(pipe):
    torch.backends.cuda.matmul.allow_tf32 = False
    names = json.loads(Path(__file__).with_name("convolutions.json").read_text())
    for name in names:
        layer = pipe.model.sd_model.get_submodule(name)
        layer.forward = convolution_forward(layer)


def main():
    requests = read_requests(__doc__)
    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    checkpoint = snapshot_download(**config["checkpoint"])
    # The original VQGAN file includes Lightning metadata and a NumPy float64.
    metadata = [
        ModelCheckpoint,
        np.dtype,
        np.dtypes.Float64DType,
        np.core.multiarray.scalar,
    ]
    with torch.serialization.safe_globals(metadata):
        generate_videos(checkpoint, requests, configure=configure_pipeline)


if __name__ == "__main__":
    main()
