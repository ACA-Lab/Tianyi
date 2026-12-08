"""Decode FP8 parameters in the try-on diffusion forward on MLU590."""

from contextvars import ContextVar
from functools import wraps

import torch

from tianyi.platforms.MLU_590.fp8 import widen
from tianyi.platforms.MLU_590.precision import set_precision

_diffusion_modules = ContextVar("qwen_diffusion_modules", default=frozenset())


def cast_parameter(module, value, dtype):
    if (
        id(module) in _diffusion_modules.get()
        and type(value) in (torch.Tensor, torch.nn.Parameter)
        and value.device.type == "mlu"
        and value.dtype == torch.float8_e4m3fn
        and dtype in (torch.bfloat16, torch.float16)
    ):
        return widen(value.contiguous(), dtype)
    return value.to(dtype=dtype)


def configure():
    set_precision(convolution_tf32=False)
    from comfy.model_base import QwenImage
    from comfy.samplers import CFGGuider

    original = CFGGuider.sample

    @wraps(original)
    def sample(guider, *args, **kwargs):
        model = guider.model_patcher.model
        if type(model) is not QwenImage:
            return original(guider, *args, **kwargs)
        modules = frozenset(id(layer) for layer in model.diffusion_model.modules())
        token = _diffusion_modules.set(modules)
        try:
            return original(guider, *args, **kwargs)
        finally:
            _diffusion_modules.reset(token)

    CFGGuider.sample = sample
