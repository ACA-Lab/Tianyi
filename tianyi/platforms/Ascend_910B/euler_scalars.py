"""Keep Euler scheduler scalars in FP32 until each latent operation finishes."""

from functools import wraps

import torch
from torch.overrides import TorchFunctionMode


class ScalarPrecision(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        name = func.__name__
        if (
            name in ("mul", "__mul__", "div", "__truediv__")
            and len(args) == 2
            and not kwargs
        ):
            x, y = args
            if isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor):
                if x.ndim == 0 and name in ("mul", "__mul__"):
                    x, y = y, x
                if (
                    x.ndim == 4
                    and x.dtype == torch.float16
                    and y.ndim == 0
                    and y.dtype == torch.float32
                    and y.device.type == "cpu"
                ):
                    return func(x.float(), y).to(x.dtype)
        return func(*args, **(kwargs or {}))


def preserve_scalars(method):
    @wraps(method)
    def call(*args, **kwargs):
        with ScalarPrecision():
            return method(*args, **kwargs)

    return call


def load_pipeline(config, device):
    from tianyi.models.stable_diffusion_xl import load_pipeline as load_sdxl

    pipe = load_sdxl(config, device=device)
    return use_euler_scalars(pipe)


def use_euler_scalars(pipe):
    pipe.prepare_latents = preserve_scalars(pipe.prepare_latents)
    pipe.scheduler.scale_model_input = preserve_scalars(
        pipe.scheduler.scale_model_input
    )
    pipe.scheduler.step = preserve_scalars(pipe.scheduler.step)
    return pipe


def load_with_clip_activations(config, device):
    from tianyi.platforms.Ascend_910B.sdxl import use_clip_activations

    pipe = load_pipeline(config, device=device)
    use_clip_activations(pipe)
    return pipe
