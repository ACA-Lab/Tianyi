"""Run Alice's two Wan experts with FP8 storage on MLU590."""

from pathlib import Path

import torch
from diffusers.hooks import layerwise_casting
from diffusers.utils import export_to_video

from tianyi.models.alice_t2v_14b_moe.infer import load_pipeline
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.fp8 import narrow, widen
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/alice_t2v_14b_moe/config.json"
FP8 = torch.float8_e4m3fn
BF16 = torch.bfloat16


class ExpertCastingHook(layerwise_casting.LayerwiseCastingHook):
    def cast(self, module, dtype):
        def convert(value):
            if value.device.type == "mlu":
                if value.dtype == FP8 and dtype == BF16:
                    return widen(value.contiguous(), BF16)
                if value.dtype == BF16 and dtype == FP8:
                    return narrow(value.contiguous())
            if value.is_floating_point() or value.is_complex():
                return value.to(dtype=dtype, non_blocking=self.non_blocking)
            return value

        module._apply(convert)

    def pre_forward(self, module, *args, **kwargs):
        self.cast(module, self.compute_dtype)
        return args, kwargs

    def post_forward(self, module, output):
        self.cast(module, self.storage_dtype)
        return output


def load_mlu_pipeline(config):
    set_precision()
    # Only the hooks registered while loading Alice need the MLU casts.
    original = layerwise_casting.LayerwiseCastingHook
    layerwise_casting.LayerwiseCastingHook = ExpertCastingHook
    try:
        return load_pipeline(config)
    finally:
        layerwise_casting.LayerwiseCastingHook = original


if __name__ == "__main__":
    run_cli(
        load_mlu_pipeline,
        CONFIG,
        save_video=export_to_video,
        offload_device="mlu:0",
    )
