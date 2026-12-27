"""Animate a reference frame with LTX-2.3 Distilled on Ascend 910B."""

from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.models.normalization import RMSNorm

from tianyi.models.ltx23_distilled_diffusers_i2v.infer import first_frame, load_pipeline
from tianyi.models.video_diffusion import run_cli, write_rounded_video
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32

original_forward = RMSNorm.forward


def rms_norm(layer, hidden_states):
    # The NPU kernel requires a scale parameter even for non-affine layers.
    if layer.weight is not None or hidden_states.device.type != "npu":
        return original_forward(layer, hidden_states)
    variance = hidden_states.float().square().mean(-1, keepdim=True)
    return (hidden_states * torch.rsqrt(variance + layer.eps)).to(hidden_states.dtype)


if __name__ == "__main__":
    use_fp32()
    with patch.object(RMSNorm, "forward", rms_norm), cpu_generator():
        run_cli(
            load_pipeline,
            Path(__file__).resolve().parents[3]
            / "models/ltx23_distilled_diffusers_i2v/config.json",
            image_conditioned=True,
            prepare_condition=first_frame,
            save_video=write_rounded_video,
            device="npu:0",
        )
