"""Run JiT-H/32 with FP32 attention and a CPU Heun schedule."""

import sys
from functools import partial

import torch
import torch.nn.functional as F
from diffusers import FlowMatchHeunDiscreteScheduler

from tianyi.models.jit_h_32.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import draw_noise


class HeunScheduler(FlowMatchHeunDiscreteScheduler):
    def set_timesteps(self, num_inference_steps, device=None):
        super().set_timesteps(num_inference_steps, device="cpu")


class JiTOps:
    silu = staticmethod(F.silu)
    interpolate = staticmethod(F.interpolate)

    @staticmethod
    def scaled_dot_product_attention(query, key, value, *, dropout_p):
        if dropout_p:
            raise ValueError("JiT inference requires attention dropout to be disabled")
        scale = query.size(-1) ** -0.25
        scores = (query * scale) @ (key.transpose(-1, -2) * scale)
        return torch.softmax(scores, dim=-1) @ value


def prepare_pipeline(pipe):
    pipe.scheduler = HeunScheduler.from_config(pipe.scheduler.config)
    pipeline = sys.modules[type(pipe).__module__]
    transformer = sys.modules[type(pipe.transformer).__module__]
    pipeline.randn_tensor = partial(draw_noise, fused_angle=True)
    transformer.F = JiTOps


if __name__ == "__main__":
    use_fp32()
    main(device="npu:0", prepare_pipeline=prepare_pipeline)
