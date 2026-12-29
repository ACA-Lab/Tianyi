"""Run TwinFlow on Ascend 910B with the original FP64 sampler on CPU."""

from pathlib import Path

import torch
from unified_sampler import UnifiedSampler

from tianyi.models.twinflow import run as generate
from tianyi.platforms.Ascend_910B.device import use_fp32


class CPUSampler(UnifiedSampler):
    # TwinFlow integrates in FP64. Only the model step runs on the NPU.
    def sampling_loop(self, noise, model_fn, **kwargs):
        def step(x, t, tt, **condition):
            return model_fn(
                x.to("npu:0"), t=t.to("npu:0"), tt=tt.to("npu:0"), **condition
            ).cpu()

        return super().sampling_loop(noise.cpu(), step, **kwargs)


def run(name, load_model, description, *, float_output=False):
    use_fp32()
    torch.set_num_threads(4)
    config = Path(__file__).resolve().parents[2] / "models" / name / "config.json"
    generate(
        load_model,
        config,
        description,
        float_output=float_output,
        sampling_loop=CPUSampler().sampling_loop,
    )
