"""Match the first Gemma RMSNorm in the positive prompt encoder."""

from functools import partial
from unittest.mock import patch

import numpy as np
import torch
from nodes import CLIPTextEncode


def rms_norm(layer, x):
    width = x.shape[-1]
    values = x.detach().cpu().reshape(-1, width).numpy()
    # A100 sums four values per lane before the warp reduction.
    squares = (values * values).reshape(len(values), -1, 32, 4)
    lanes = squares[:, 0].copy()
    for block in squares[:, 1:].transpose(1, 0, 2, 3):
        lanes += block
    total = lanes[:, :, 0] + lanes[:, :, 1] + lanes[:, :, 2] + lanes[:, :, 3]
    while total.shape[1] > 1:
        total = total[:, ::2] + total[:, 1::2]
    variance = total * np.float32(1 / width) + np.float32(layer.eps)
    offsets = np.load("/assets/aim-rsqrt.npy", mmap_mode="r")
    index = (variance.view(np.int32) - (127 << 23)) & 0xFFFFFF
    inverse = (1 / np.sqrt(variance.astype(np.float64))).astype(np.float32)
    inverse.view(np.int32)[:] += offsets[index]
    scale = (layer.weight.detach().cpu().float() + 1).bfloat16().float()
    return torch.from_numpy(values * inverse * scale.numpy()).view_as(x).to(x)


class IngredientsPositiveEncode(CLIPTextEncode):
    def encode(self, clip, text):
        layer = clip.cond_stage_model.gemma3_12b.transformer.model.layers[
            0
        ].input_layernorm
        with patch.object(layer, "forward", partial(rms_norm, layer)):
            return super().encode(clip, text)


NODE_CLASS_MAPPINGS = {"IngredientsPositiveEncode": IngredientsPositiveEncode}
