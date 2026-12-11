"""Generate AnimeGen videos with FP8 expert storage on MLU590."""

import sys
from pathlib import Path

import torch

from tianyi.models.video_diffusion import run_cli, write_rounded_video
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/animegen_t2v/config.json"


def load_mlu_pipeline(config):
    from diffusers.hooks import layerwise_casting

    from tianyi.models.animegen_t2v.infer import load_pipeline

    class ExpertCastingHook(layerwise_casting.LayerwiseCastingHook):
        def bridge(self, module):
            weight = next(module.parameters(), None)
            if weight is None:
                weight = next(module.buffers(), None)
            if (
                weight is not None
                and weight.device.type == "mlu"
                and self.storage_dtype == torch.float8_e4m3fn
                and self.compute_dtype == torch.bfloat16
            ):
                module.to(dtype=torch.float32, non_blocking=self.non_blocking)

        def pre_forward(self, module, *args, **kwargs):
            self.bridge(module)
            return super().pre_forward(module, *args, **kwargs)

        def post_forward(self, module, output):
            self.bridge(module)
            return super().post_forward(module, output)

    torch.set_num_threads(4)
    set_precision()
    original = layerwise_casting.LayerwiseCastingHook
    layerwise_casting.LayerwiseCastingHook = ExpertCastingHook
    try:
        return load_pipeline(config)
    finally:
        layerwise_casting.LayerwiseCastingHook = original


if __name__ == "__main__":
    sys.modules["transformer_engine"] = None
    import transformers.integrations.deepspeed as deepspeed

    deepspeed.is_deepspeed_available = lambda: False
    run_cli(
        load_mlu_pipeline,
        CONFIG,
        save_video=write_rounded_video,
        offload_device="mlu:0",
        generator_device="mlu:0",
    )
