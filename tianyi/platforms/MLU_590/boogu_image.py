"""Prepare Boogu's native pipeline and model offload on MLU590."""

import os
import sys

import torch

from tianyi.platforms.MLU_590.precision import set_precision


class RMSNorm(torch.nn.Module):
    def __init__(self, hidden_size, eps=1e-5, device=None, dtype=None):
        super().__init__()
        self.eps = eps
        self.weight = torch.nn.Parameter(
            torch.ones(hidden_size, device=device, dtype=dtype)
        )
        self.register_parameter("bias", None)

    def forward(self, states):
        values = states.float()
        scale = 1 / torch.sqrt(values.square().mean(-1, keepdim=True) + self.eps)
        return ((values * scale) * self.weight.float()).to(states.dtype)


def prepare_runtime():
    from boogu.utils import import_utils

    os.environ["device"] = "mlu:0"
    sys.modules.setdefault("torchao", None)
    import_utils._flash_attn_available = False
    torch.mlu.set_device(0)
    set_precision()

    from boogu.models.transformers import block_lumina2, transformer_boogu
    from boogu.pipelines.boogu import pipeline_boogu
    from boogu.utils.validator_utils import get_device_validator

    def validate_device(additional_types=None):
        return get_device_validator([*(additional_types or ()), "mlu", "mlu:0"])

    transformer_boogu.RMSNorm = block_lumina2.RMSNorm = RMSNorm
    pipeline_boogu.get_device_validator = validate_device
