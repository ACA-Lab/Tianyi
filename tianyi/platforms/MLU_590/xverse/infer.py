"""Generate images with the XVerse text-to-image preset on MLU590."""

import sys
from functools import partial
from pathlib import Path

import torch
from torch.nn.functional import layer_norm
from torch.overrides import TorchFunctionMode

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def native_layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-5):
    return torch.ops.aten.native_layer_norm.default(
        input, normalized_shape, weight, bias, eps
    )[0]


class XVerseLayerNorm(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is layer_norm:
            func = native_layer_norm
        return func(*args, **(kwargs or {}))


if __name__ == "__main__":
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None
    from tianyi.models.xverse import infer

    torch.set_grad_enabled(False)
    set_precision()
    with XVerseLayerNorm():
        run_cli(
            infer.load_pipeline,
            Path(infer.__file__).with_name("config.json"),
            __doc__,
            generate=partial(infer.generate, device="mlu:0"),
        )
