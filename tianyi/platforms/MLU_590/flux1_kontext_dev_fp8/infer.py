"""Edit images with the 6chan FLUX.1 Kontext FP8 checkpoint on MLU590."""

import os
from functools import wraps
from pathlib import Path

import torch
from torch.overrides import TorchFunctionMode

from tianyi.models.image_to_image import run_cli

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/flux1_kontext_dev_fp8/config.json"
)


class FP8WeightCast(TorchFunctionMode):
    """Stage the unsupported FP8-to-BF16 weight cast through FP32."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if (
            func is torch.Tensor.to
            and kwargs.get("dtype") is torch.bfloat16
            and args[0].device.type == "mlu"
            and args[0].dtype is torch.float8_e4m3fn
        ):
            return func(args[0].to(torch.float32), *args[1:], **kwargs)
        return func(*args, **kwargs)


def main():
    os.environ["TIANYI_MLU_LTX_CNNL_TF32"] = "1"
    import comfy.ops

    from tianyi.models.flux1_kontext_dev_fp8.infer import edit, load_pipeline

    cast_bias_weight = comfy.ops.cast_bias_weight

    @wraps(cast_bias_weight)
    def cast_weight(*args, **kwargs):
        with FP8WeightCast():
            return cast_bias_weight(*args, **kwargs)

    comfy.ops.cast_bias_weight = cast_weight
    run_cli(load_pipeline, edit, CONFIG, __doc__)


if __name__ == "__main__":
    main()
