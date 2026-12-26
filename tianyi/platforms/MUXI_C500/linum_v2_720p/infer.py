"""Generate 720p video with Linum-v2 on MetaX C500."""

import ctypes
from functools import partial
from unittest.mock import patch

import torch
from linum_v2.models import attention, text2video

from tianyi.models.linum_v2_720p import infer
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal

project = ctypes.CDLL("/opt/tianyi/morgenstern-t5.so").project
project.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3
project.restype = None


def project_patches(layer, x):
    # Linum's 1 × 2 × 2 patches use spatial offsets before the input channels.
    batch, channels, frames, height, width = x.shape
    rows = batch * frames * (height // 2) * (width // 2)
    inputs = (
        x.cpu()
        .bfloat16()
        .view(batch, channels, frames, height // 2, 2, width // 2, 2)
        .permute(0, 2, 3, 5, 4, 6, 1)
        .reshape(rows, channels * 4)
        .float()
    )
    outputs = layer.out_channels
    weights = (
        layer.weight.cpu()
        .bfloat16()
        .reshape(outputs // 16, 16, channels, 4)
        .permute(0, 3, 2, 1)
        .contiguous()
        .float()
    )
    y = torch.empty(rows, outputs, dtype=torch.float32, device="cpu")
    project(
        inputs.data_ptr(), weights.data_ptr(), y.data_ptr(), rows, channels * 4, outputs
    )
    y = y.bfloat16() + layer.bias.cpu().bfloat16()
    return (
        y.view(batch, frames, height // 2, width // 2, outputs)
        .movedim(-1, 1)
        .contiguous()
        .to(x.device)
    )


class InitialNoise(text2video.StackedRandomGenerator):
    def randn(self, size, **kwargs):
        # Advance the device generator before rounding the A100 draw to BF16.
        noise = super().randn(size, **kwargs)
        values = normal(self.generators[0].initial_seed(), noise.numel())
        return noise.copy_(torch.from_numpy(values).bfloat16().view_as(noise))


def main():
    load = infer.Linum_v2_Text2Video.from_pretrained

    def load_model(checkpoint_path):
        model = load(checkpoint_path)
        layer = model.model.patch_embedding
        layer.forward = partial(project_patches, layer)
        return model

    with (
        patch.object(attention, "FLASH_ATTN_AVAILABLE", False),
        patch.object(text2video, "StackedRandomGenerator", InitialNoise),
        patch.object(infer.Linum_v2_Text2Video, "from_pretrained", load_model),
    ):
        infer.main()


if __name__ == "__main__":
    main()
