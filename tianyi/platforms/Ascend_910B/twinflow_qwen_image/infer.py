"""Generate images with TwinFlow Qwen-Image on Ascend 910B."""

from pathlib import Path
from types import MethodType

import torch
from diffusers.models.normalization import RMSNorm
from unified_sampler import UnifiedSampler

from tianyi.models.twinflow import run
from tianyi.models.twinflow_qwen_image.infer import OffloadedQwenImage
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.qwen_edit import real_rope, rms_norm


class CPUSampler(UnifiedSampler):
    # TwinFlow integrates in FP64. Only the model step runs on the NPU.
    def sampling_loop(self, noise, model_fn, **kwargs):
        def step(x, t, tt, **condition):
            return model_fn(
                x.to("npu:0"), t=t.to("npu:0"), tt=tt.to("npu:0"), **condition
            ).cpu()

        return super().sampling_loop(noise.cpu(), step, **kwargs)


def load_model(snapshot):
    model = OffloadedQwenImage(str(snapshot), aux_time_embed=True, device="cpu")
    model.prompt_device = "npu:0"
    for component in (model.model.transformer, model.model.vae):
        for layer in component.modules():
            if isinstance(layer, RMSNorm):
                layer.forward = MethodType(rms_norm, layer)
    model.model.enable_model_cpu_offload(device="npu:0")
    return model


if __name__ == "__main__":
    use_fp32()
    torch.set_num_threads(4)
    config = (
        Path(__file__).resolve().parents[3] / "models/twinflow_qwen_image/config.json"
    )
    with real_rope():
        run(load_model, config, __doc__, float_output=True, sampler_class=CPUSampler)
