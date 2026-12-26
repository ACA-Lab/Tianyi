"""Use the selected model's original precision regions on actual MLU."""

import torch


def autocast(enabled=True, dtype=torch.float16, cache_enabled=True):
    return torch.autocast(
        device_type="mlu",
        dtype=dtype,
        enabled=enabled and dtype in (torch.float16, torch.bfloat16),
        cache_enabled=cache_enabled,
    )
