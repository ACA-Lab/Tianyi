"""Project the Gemma hidden states in ten BF16 blocks on MLU590."""

from functools import wraps
from types import MethodType

import torch
from comfy.ops import CastBiasWeightContext, run_every_op
from comfy.text_encoders.lt import LTXAVTEModel
from torch.nn import functional as F

from tianyi.platforms.MLU_590.ltx_gguf_nodes import (
    NODE_CLASS_MAPPINGS as NODE_CLASS_MAPPINGS,
)
from tianyi.platforms.MLU_590.ltx_rms_norm import install_bf16_rms_norm


def project(layer, x):
    if x.dtype != torch.bfloat16 or x.device.type != "mlu":
        raise ValueError("Expected BF16 Gemma states on MLU")
    run_every_op()
    with CastBiasWeightContext(layer, x, offloadable=True) as (weight, bias):
        if bias is not None or weight.shape != (3840, 188160):
            raise ValueError("Expected the LTX-2 Gemma projection without bias")
        # Round each partial product to BF16 before accumulating in FP32.
        blocks = zip(x.chunk(10, dim=-1), weight.chunk(10, dim=1), strict=True)
        total = None
        for features, columns in blocks:
            part = F.linear(features.contiguous(), columns.contiguous()).float()
            if total is None:
                total = part
            else:
                total.add_(part)
        return total.to(x.dtype)


initialize = LTXAVTEModel.__init__


@wraps(initialize)
def init_encoder(self, *args, **kwargs):
    initialize(self, *args, **kwargs)
    if self.text_projection_type == "single_linear":
        layer = self.text_embedding_projection
        layer.forward = MethodType(project, layer)


install_bf16_rms_norm()
LTXAVTEModel.__init__ = init_encoder
